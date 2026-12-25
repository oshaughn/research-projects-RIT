"""RIFT Pipeline specification."""

import configparser
import glob
import os
import re
import stat
import subprocess
import shutil
import tempfile
from urllib.parse import unquote, urlparse
from pathlib import Path

from ligo.gracedb.rest import HTTPError

from asimov import config, logger
from asimov.utils import set_directory

from asimov.pipeline import Pipeline, PipelineException, PipelineLogger

try:
    from asimov.pipeline import PESummaryPipeline
except ImportError:
    # ASIMOV >= 0.7 supplies PESummary as a separate pipeline plugin.
    PESummaryPipeline = None

from asimov.utils import update

import numpy as np

try: 
    from asimov import auth
    my_auth_decorator = auth.refresh_scitoken
except:
    my_auth_decorator =lambda x: x


class Rift(Pipeline):
    """
    The RIFT Pipeline.

    Parameters
    ----------
    production : :class:`asimov.Production`
       The production object.
    category : str, optional
        The category of the job.
        Defaults to "C01_offline".
    """

    name = "RIFT"
    STATUS = {"wait", "stuck", "stopped", "running", "finished"}
    log_patterns = ["*.out", "*.err", "*.log"]
    _MAX_LEGACY_LOG_BYTES = 1_000_000

    def __init__(self, production, category=None):
        super(Rift, self).__init__(production, category)
        # Logger set by top-level class
#        self.logger = logger.getChild(
#            f"analysis.{production.event.name}/{production.name}"
        self.logger.info("Using the RIFT pipeline (rift.py)")
        if 'RIFT_ASIMOV_INI' in os.environ:
            self.config_template = os.getenv('RIFT_ASIMOV_INI')
        else:
            # FIXME: should use importlib in future!
#            import RIFT.lalsimutils
#            self.config_template = RIFT.lalsimutils.__file__.replace("lalsimutils.py","asimov/rift.ini")
            from importlib import resources as impresources
            self.config_template = str(impresources.files("RIFT"))+"/asimov/rift.ini"
        if not production.pipeline.lower() == "rift":
            raise PipelineException

        if "bootstrap" in self.production.meta:
            self.bootstrap = self.production.meta["bootstrap"]
        else:
            self.bootstrap = False

        self._create_ledger_entries()

    def _create_ledger_entries(self):
        """Create entries in the ledger which might be required in the templating."""
        # Rimsky writes Bilby-style prior names into the shared Asimov event.
        # Add RIFT's legacy aliases without removing the keys Bilby consumes.
        from RIFT.rimsky import normalize_event_metadata
        normalized = normalize_event_metadata(self.production.meta)
        self.production.meta.clear()
        self.production.meta.update(normalized)
        if "sampler" not in self.production.meta:
            self.production.meta["sampler"] = {}
        required_args = {
            "sampler": {"ile", "cip"},
            "likelihood": {"marginalization", "assume"},
        }
        for section in required_args.keys():
            section_data = self.production.meta[section]
            for section_arg in required_args[section]:
                if section_arg not in section_data:
                    section_data[section_arg] = {}

    def _get_psds(self, format="ascii"):
        """Return PSD assets across the ASIMOV 0.5, 0.7, and 0.8 APIs."""
        legacy_getter = getattr(self.production, "get_psds", None)
        if callable(legacy_getter):
            assets = legacy_getter(format)
        else:
            attribute = "xml_psds" if format == "xml" else "psds"
            assets = getattr(self.production, attribute, {}) or {}
        if format == "xml" and isinstance(assets, dict):
            return list(assets.values())
        return assets

    def _detector_for_psd(self, psdfile):
        """Identify a PSD's detector without assuming a filename ordering."""
        filename = Path(psdfile).name.upper()
        matches = [
            ifo.upper()
            for ifo in self.production.meta.get("interferometers", [])
            if ifo.upper() in filename
        ]
        if len(matches) != 1:
            raise PipelineException(
                "RIFT cannot identify a unique detector for PSD {}".format(psdfile),
                production=self.production.name,
            )
        return matches[0]

    def _convert_psd(self, ascii_format, ifo, dryrun=False):
        """Convert one on-disk ASCII PSD into RIFT's XML representation."""
        ascii_format = os.path.abspath(os.path.expanduser(ascii_format))
        if not os.path.isfile(ascii_format):
            raise PipelineException(
                "RIFT PSD for {} does not exist: {}".format(ifo, ascii_format),
                production=self.production.name,
            )

        command = [
            "convert_psd_ascii2xml",
            "--fname-psd-ascii",
            ascii_format,
            "--ifo",
            ifo.upper(),
            "--conventional-postfix",
        ]
        if dryrun:
            print(" ".join(command))
            return command

        try:
            converted = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
        except FileNotFoundError as exc:
            raise PipelineException(
                "RIFT PSD conversion executable is unavailable: {}".format(
                    command[0]
                ),
                production=self.production.name,
            ) from exc
        if converted.returncode != 0:
            output = converted.stdout.decode(errors="replace")
            raise PipelineException(
                "RIFT could not convert the {} PSD {}:\n{}".format(
                    ifo, ascii_format, output
                ),
                production=self.production.name,
            )

        xml_path = os.path.abspath("{}-psd.xml.gz".format(ifo.upper()))
        if not os.path.isfile(xml_path):
            raise PipelineException(
                "RIFT PSD conversion did not create {}".format(xml_path),
                production=self.production.name,
            )
        return xml_path

    def _prepare_frame_caches(self):
        """Create LAL cache files for local frames supplied by Rimsky."""
        if self.production.meta.get("orchestrator") != "rimsky":
            return {}
        data = self.production.meta.get("data", {})
        data_files = data.get("data files", {})
        if not isinstance(data_files, dict) or not data_files:
            return {}

        cache_dir = Path(self.production.event.work_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        caches = {}
        for detector, files in data_files.items():
            if isinstance(files, (str, os.PathLike)):
                files = [files]
            if not isinstance(files, (list, tuple)):
                raise PipelineException(
                    "RIFT Rimsky frame list for {} is malformed".format(detector),
                    production=self.production.name,
                )

            entries = []
            for filename in files:
                frame = Path(filename).expanduser().resolve()
                match = re.search(r"-(\d+)-(\d+)\.gwf$", frame.name)
                if not frame.is_file() or match is None:
                    raise PipelineException(
                        "RIFT Rimsky frame is missing or has no GPS/duration suffix: {}".format(
                            frame
                        ),
                        production=self.production.name,
                    )
                start, duration = match.groups()
                entries.append(
                    "{} RIMSKY {} {} {}".format(
                        detector[0].upper(), start, duration, frame.as_uri()
                    )
                )

            cache = cache_dir / "{}-rimsky.cache".format(detector)
            cache.write_text("\n".join(entries) + "\n", encoding="utf-8")
            caches[detector] = str(cache)

        data["frame cache"] = caches
        return caches

    # Top-level groups a PESummary metafile carries that are not analysis labels
    _PESUMMARY_RESERVED = ('version', 'history')

    def _resolve_bootstrap_file(self):
        """
        Resolve an explicitly-specified bootstrap posterior file, if any.

        Set ``scheduler: bootstrap file:`` to point RIFT straight at a
        PESummary metafile, bypassing the dependency scan entirely.  Use this
        when the file is already on disk and you do not want to express it as
        an asimov dependency - notably when bootstrapping from an offline PE
        run that RIFT does not otherwise need to wait for.

        The string may contain ``{event}``/``<event>`` and
        ``{analysis}``/``<analysis>``, and may contain shell wildcards, in
        which case exactly one match is required.

        Returns None if the setting is absent.  Raises PipelineException if it
        is present but does not resolve to exactly one existing file - an
        explicit request that cannot be honoured must never fall back silently.
        """
        template = self.production.meta.get('scheduler', {}).get('bootstrap file')
        if not template:
            return None

        for token, value in (('event', self.production.event.name),
                             ('analysis', self.production.name)):
            template = template.replace('{%s}' % token, value)
            template = template.replace('<%s>' % token, value)

        if any(ch in template for ch in '*?['):
            import glob as _glob
            matches = sorted(_glob.glob(template))
            if len(matches) != 1:
                raise PipelineException(
                    "RIFT bootstrap: 'bootstrap file' pattern {} matched {} files, "
                    "need exactly 1: {}".format(template, len(matches), matches),
                    production=self.production.name)
            template = matches[0]

        if not os.path.exists(template):
            raise PipelineException(
                "RIFT bootstrap: 'bootstrap file' {} does not exist".format(template),
                production=self.production.name)

        self.logger.info("RIFT bootstrap: using explicit file {}".format(template))
        return template

    def _dataset_label(self, posterior_file):
        """
        The PESummary label, or None for a raw Bilby JSON/HDF5 result.

        An explicit ``dataset:`` is returned as-is without opening the file,
        preserving the previous ``if "dataset" not in self.production.meta``
        short-circuit: existing ledgers that pin a dataset must keep building
        even if the source metafile has since moved or become unreadable, as
        long as the bootstrap grid itself is already present.

        Otherwise auto-derive, requiring exactly one candidate so an ambiguous
        metafile fails here rather than by silently bootstrapping from whichever
        label sorted first.
        """
        requested = self.production.meta.get('dataset')
        if requested:
            return requested

        from RIFT.misc.bootstrap import posterior_label
        try:
            return posterior_label(posterior_file)
        except (ValueError, OSError) as exc:
            raise PipelineException("RIFT bootstrap: {}".format(exc),
                                    production=self.production.name) from exc

    def _convert_bootstrap_grid(self, posterior_file, bootstrap_file, ascii_file):
        """Convert a posterior to a grid, and propagate conversion failures."""
        from RIFT.misc.bootstrap import dump_samples
        try:
            Path(bootstrap_file).parent.mkdir(parents=True, exist_ok=True)
            samples = dump_samples(posterior_file, self.production.meta.get('dataset'), ascii_file)
            reference = self.production.meta.get('waveform', {}).get(
                'reference frequency', self.production.meta.get('likelihood', {}).get('start frequency'))
            if (reference is not None and 'eccentricity' in samples.dtype.names
                    and np.any(samples['eccentricity'] > 0) and 'f_ref' in samples.dtype.names
                    and not np.allclose(samples['f_ref'], float(reference), rtol=0, atol=1e-8)):
                raise ValueError('Eccentric bootstrap reference frequency differs from the target; '
                                 'transport the posterior to the target reference frequency first')
            executable = shutil.which('convert_output_format_inference2ile')
            if executable is None:
                raise ValueError('convert_output_format_inference2ile is not on PATH')
            command = [executable, '--posterior-samples', str(ascii_file),
                       '--output-xml', str(bootstrap_file)]
            assumptions = self.production.meta.get('likelihood', {}).get('assume', [])
            sampler = dict(self.production.meta.get('sampler', {}))
            sampler.update(sampler.get('extra eccentric arguments', {}) or {})
            if 'eccentric' in assumptions:
                command.append('--add-eccentricity-params')
                for edge in ('min', 'max'):
                    if 'force-ecc-' + edge in sampler:
                        command += ['--ecc-' + edge, str(sampler['force-ecc-' + edge])]
            if ('no spin' in assumptions
                    or self.production.meta.get('waveform', {}).get('non-spin', False)):
                command.append('--use-no-spin')
            elif 'nonprecessing' in assumptions:
                command.append('--use-aligned-spin')
            scheduler = self.production.meta.get('scheduler', {})
            if 'bootstrap size' in scheduler:
                command += ['--target-size', str(int(scheduler['bootstrap size']))]
            if reference is not None:
                command += ['--fref', str(reference)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            if not os.path.isfile(bootstrap_file):
                raise ValueError('Converter did not produce {}'.format(bootstrap_file))
        except (ValueError, KeyError, OSError, ImportError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, 'stderr', None) or str(exc)
            raise PipelineException('RIFT bootstrap conversion failed: {}'.format(detail),
                                    production=self.production.name) from exc

    def _find_posterior(self):
        """
        Find the input posterior samples.

        An explicit ``scheduler: bootstrap file:`` wins; otherwise fall back to
        scanning dependencies for the first that publishes a 'samples' asset.
        """
        posterior_file = self._resolve_bootstrap_file()
        if posterior_file:
            self.production.meta['dataset'] = self._dataset_label(posterior_file)
            return posterior_file

        if self.production.dependencies:
            productions = {}
            for production in self.production.event.productions:
                productions[production.name] = production
            for previous_job in self.production.dependencies:
                try:
                    previous_assets = productions[previous_job].pipeline.collect_assets()
                    self.logger.info("RIFT: previous job assets" + str(previous_assets))
                    if "samples" in previous_assets:
                        posterior_file = previous_assets['samples']
                        if isinstance(posterior_file, (list, tuple)):
                            if len(posterior_file) != 1:
                                raise PipelineException(
                                    "RIFT bootstrap: {} publishes {} sample files; "
                                    "need exactly one posterior file".format(
                                        previous_job, len(posterior_file)),
                                    production=self.production.name)
                            posterior_file = posterior_file[0]
                        self.production.meta['dataset'] = self._dataset_label(posterior_file)
                        return posterior_file
                except PipelineException:
                    raise
                except Exception as exc:
                    # Historically silent. A dependency that publishes 'samples'
                    # in a form we cannot read (e.g. the bilby pipeline, which
                    # returns a *list* of raw result files) used to leave the
                    # run with no bootstrap and no message.
                    self.logger.warning(
                        "RIFT bootstrap: could not use samples from {}: {}".format(
                            previous_job, exc))
        else:
            self.logger.error("Could not find an analysis providing posterior samples to analyse.")

    def _reuse_existing_bootstrap(self, bootstrap_file, posterior_file):
        """Fail closed unless reuse of an unprovenanced grid is explicit."""
        if not os.path.exists(bootstrap_file):
            return False
        if not self.production.meta['scheduler'].get(
                'bootstrap reuse existing', False):
            raise PipelineException(
                "RIFT bootstrap: existing grid {} may come from a different "
                "posterior than {}. Remove the grid, use a new analysis name, "
                "or explicitly set scheduler: bootstrap reuse existing: true."
                .format(bootstrap_file, posterior_file),
                production=self.production.name)
        self.logger.warning(
            "RIFT bootstrap: explicitly reusing existing grid {} without "
            "source provenance validation".format(bootstrap_file))
        return True

    def after_completion(self):
        if PESummaryPipeline is None:
            self.logger.info(
                "Job has completed. PESummary is managed by a separate "
                "ASIMOV postprocessing analysis."
            )
            super().after_completion()
            return

        self.logger.info("Job has completed. Running legacy PE Summary.")
        post_pipeline = PESummaryPipeline(
            production=self.production, category=self.category
        )
        cluster = post_pipeline.submit_dag()

        self.production.meta["job id"] = int(cluster)
        self.production.status = "processing"

    def _stage_calibration(self):
        return self.production.meta.get("scheduler", {}).get("stage calibration") is True

    def _scheduler_environment(self):
        """Scope the complete scheduler environment to each builder or DAGMan invocation."""
        scheduler = self.production.meta.get("scheduler", {})
        env = os.environ.copy()
        user = self.production.meta.get("user")
        if user:
            env["LIGO_USER_NAME"] = str(user)
        if "accounting group" in scheduler:
            env["LIGO_ACCOUNTING"] = str(scheduler["accounting group"])
        if "avoid hosts" in scheduler:
            env["RIFT_AVOID_HOSTS"] = ",".join(scheduler["avoid hosts"])
        if "gpu architectures" in scheduler:
            env["RIFT_REQUIRE_GPUS"] = "&&".join(
                '(DeviceName=!="{}")'.format(name) for name in scheduler["gpu architectures"])
        if "extra condor require true" in scheduler:
            env["RIFT_BOOLEAN_LIST"] = ",".join(scheduler["extra condor require true"])
        if "singularity image" in scheduler:
            env["SINGULARITY_RIFT_IMAGE"] = str(scheduler["singularity image"])
            env["SINGULARITY_BASE_EXE_DIR"] = str(scheduler["singularity base exe directory"])
        for key, value in scheduler.get("environment variables", {}).items():
            if not isinstance(key, str) or not key or "=" in key or "\0" in key + str(value):
                raise PipelineException("Invalid scheduler environment variable",
                                        production=self.production.name)
            env[key] = str(value)
        env.pop("RIFT_ASIMOV_STAGE_BILBY", None)
        if self._stage_calibration():
            env["RIFT_ASIMOV_STAGE_BILBY"] = "1"
        return env

    def _configure_staged_calibration(self):
        """Use an explicit input or the one Bilby analysis selected by needs."""
        meta = self.production.meta
        scheduler = meta["scheduler"]
        cal = meta.get("sampler", {}).get("likelihood", {}).get("calibration", {})
        if not (scheduler.get("osg") is True and
                scheduler.get("pipeline", {}).get("calibration-reweighting-osg") is True
                and cal and cal.get("sample") is True):
            raise PipelineException("Staged calibration requires OSG calibration and sampling",
                                    production=self.production.name)
        try:
            if cal.get("bilby ini file"):
                source = Path(cal["bilby ini file"])
            else:
                needs = self.production.dependencies
                upstream, = [item for item in self.production.event.productions
                             if item.name in needs and "bilby" in item.name.lower()]
                # Bilby uses flat INIs. Asimov's get_configuration() attempts
                # to parse sections, so resolve the path without parsing it.
                path = upstream.meta.get("ini")
                if (not path and upstream.meta.get("rundir") and
                        upstream.pipeline.name == "rimsky-bilby"):
                    # Rimsky leaves the flat INI in the run directory.
                    path = Path(upstream.rundir) / "bilby_config.ini"
                if not path:
                    path, = self.production.event.repository.find_prods(
                        upstream.name, upstream.category)
                source = Path(path)
            if not source.is_file() or not source.stat().st_size:
                raise ValueError("missing or empty INI: {}".format(source))
            cal["bilby ini file"] = str(source.resolve())
        except (OSError, ValueError, TypeError, IndexError) as exc:
            raise PipelineException("Expected one readable Bilby dependency INI or an explicit "
                                    "bilby ini file: {}".format(exc),
                                    production=self.production.name) from exc

    def _check_staged_calibration(self, bind=False):
        """Bind only on a fresh build. Validate again without rewriting on retries."""
        if not self._stage_calibration():
            return
        root = Path(self.production.rundir).resolve()
        try:
            detectors = set(self.production.meta.get("interferometers", []))
            frames = {}
            for line in (root / "local.cache").read_text().splitlines():
                ifo, _, _, _, url = line.split()
                parsed = urlparse(url)
                frame = Path(unquote(parsed.path)).resolve(strict=True)
                if (parsed.scheme not in ("file", "") or parsed.netloc not in ("", "localhost")
                        or frame.parent != root / "frames_dir" or ifo in frames
                        or not frame.name.startswith(ifo + "-") or frame.suffix != ".gwf"
                        or not frame.is_file() or not frame.stat().st_size):
                    raise ValueError("ambiguous or invalid staged frame: {}".format(line))
                frames[ifo] = frame
            if not frames or set(frames) != detectors:
                raise ValueError("staged frames do not match the interferometers")
            for ifo in detectors:
                if not bind and not (root / (ifo + "-psd.xml.gz")).stat().st_size:
                    raise ValueError("empty staged PSD for {}".format(ifo))
            ini = root / "bilby-calibration.ini"
            if ini.is_symlink() or ini.stat().st_nlink != 1:
                raise ValueError("expected a private calibration INI")
            pickle_job = (root / "Bilby_pickle.sub").read_text()
            if str(ini) not in pickle_job.replace('"', ' ').split() or "--data-dict" in pickle_job:
                raise ValueError("Bilby job must use the staged INI without overriding data-dict")
            job = (root / "Calib_reweight.sub").read_text()

            def field(name):
                value, = re.findall(r"(?im)^" + re.escape(name) + r"[ \t]*=[ \t]*(.*)$", job)
                if not value.strip():
                    raise ValueError("empty calibration field " + name)
                return value.strip()

            transfers = [Path(item.strip()) for item in field("transfer_input_files").split(",")]
            inputs = {item.name for item in transfers}
            envelopes = [item for item in transfers if item.name == "cal_envelopes"]
            if (len(envelopes) != 1 or not (root / envelopes[0]).is_dir()
                    or (root / envelopes[0]).resolve() != root / "cal_envelopes"):
                raise ValueError("incorrect calibration envelope transfer")
            expected = {"cal_envelopes", "calmarg_data_dump.pickle", "extrinsic_posterior_samples.dat"}
            if (not expected.issubset(inputs) or field("should_transfer_files").upper() != "YES"
                    or "--use_local_cal_files" not in field("arguments").split()):
                raise ValueError("incomplete calibration sandbox")
            if field("universe").lower() == "container":
                field("container_image")
            else:
                field("MY.SingularityImage")
            args = field("arguments").replace('"', ' ').split()
            outputs = {name.strip() for name in field("transfer_output_files").split(",")}
            merge = root / "CAL_REWEIGHT_COMBINE.sub"
            if "--start_index" in args or "--end_index" in args:
                if (not {"--start_index", "--end_index"}.issubset(args)
                        or outputs != {"weight_files"} or "weight_files/" not in merge.read_text()):
                    raise ValueError("missing calibration batch or weight merge")
            else:
                required = {"weights.dat", "reweighted_posterior_samples.dat"}
                if "--dump_cal_realization" in args:
                    required.add("weights.extended_posterior")
                if outputs != required or merge.exists():
                    raise ValueError("invalid single-job calibration outputs")
            data = ",".join("{}:{}".format(k, frames[k]) for k in sorted(frames))
            original = ini.read_text()
            from RIFT.calmarg.calibration import constant_calibration_detectors
            mapping, = re.findall(r"(?im)^[ \t]*spline-calibration-envelope-dict[ \t]*=[ \t]*(None|\{[^\n]*\})$", original)
            entries = [] if mapping == "None" else mapping[1:-1].split(",")
            mapped = {item.partition(":")[0] for item in entries}
            missing = detectors - mapped
            if missing and not missing <= constant_calibration_detectors(original):
                raise ValueError("missing staged envelope or constant uncertainties")
            staged = set()
            for ifo in detectors & mapped:
                envelope = root / "cal_envelopes" / (ifo + ".txt")
                if envelope.resolve() != envelope or not envelope.is_file() or not envelope.stat().st_size:
                    raise ValueError("missing staged envelope for {}".format(ifo))
                staged.add(ifo + ":" + str(envelope))
            if sorted(entries) != sorted(staged):
                raise ValueError("expected exactly the staged calibration envelopes")
            updated, count = re.subn(r"(?im)^[ \t]*data-dict[ \t]*=[^\n]*$",
                                     lambda _: "data-dict={ " + data + ", }", original)
            if count != 1 or (not bind and original != updated):
                raise ValueError("expected one data-dict matching the staged frames")
            if bind:
                ini.write_text(updated)
        except (OSError, ValueError) as exc:
            raise PipelineException("RIFT staged calibration: {}".format(exc),
                                    production=self.production.name) from exc

    def before_submit(self):
        # The builder already truncated and staged these frames for OSG. Never
        # replace their cache with a dependency's original frame paths.
        if self._stage_calibration():
            return
        # Check for dependencies (mainly for cache files from gwdata)
        productions = {}
        if self.production.dependencies:
          for production in self.production.event.productions:
                productions[production.name] = production
          # concatenate all cache files into main local.cache directory
          for previous_job in self.production.dependencies:
            print("assets", productions[previous_job].pipeline.collect_assets())
            self.logger.info(" Assets for RIFT job " + str(productions[previous_job].pipeline.collect_assets() ) )

            if "caches" in productions[previous_job].pipeline.collect_assets():
                cache_files = productions[previous_job].pipeline.collect_assets()['caches'].values()
                cache_files_str = ' '.join(cache_files)
                os.system(' cat {} | sort | uniq  > {}/local.cache '.format(cache_files_str, self.production.rundir))

        pass

    def _require_fresh_rundir(self, dryrun=False):
        """Reject occupied paths before any adapter writes; mkdir remains atomic.

        No directory, even an empty/provenance-only one, is adopted. lexists
        also rejects dangling symlinks. No ownership marker grants permission.
        A refusal marks the production stuck: Asimov leaves a production ready
        after a transient submit failure, and would otherwise retry forever.
        """
        rundir = self.production.rundir or os.path.join(
            os.path.expanduser("~"), self.production.event.name, self.production.name
        )
        rundir = os.path.abspath(os.path.expanduser(rundir))
        if not dryrun:
            self.production.rundir = rundir
        if os.path.lexists(rundir):
            if not dryrun:
                self.production.status = "stuck"
            raise PipelineException(
                f"RIFT run directory already exists: {rundir}. Choose a fresh "
                "run directory; existing runs are never overwritten.",
                production=self.production.name,
            )

    def _bootstrap_source_requested(self):
        """A nonempty file wins; false/missing upstream and empty files are disabled."""
        scheduler = self.production.meta.get("scheduler", {})
        return (bool(scheduler.get("bootstrap file"))
                or bool(scheduler.get("bootstrap upstream", False)))

    def _bootstrap_coinc_requested(self):
        scheduler = self.production.meta.get("scheduler", {})
        requested = scheduler.get("bootstrap coinc", False)
        if type(requested) is not bool:
            raise PipelineException(
                "scheduler.bootstrap coinc must be a YAML boolean",
                production=self.production.name,
            )
        if requested and not self._bootstrap_source_requested():
            raise PipelineException(
                "bootstrap coinc requires a configured bootstrap source",
                production=self.production.name,
            )
        return requested

    def _convert_bootstrap_coinc(self, bootstrap_file, environment):
        """Select a private validated coincidence input for this invocation.

        Concurrent productions must never replace each other's selected input.
        Retain a unique directory on success; remove only our new directory on
        conversion failure. Canonical event coincidence inputs remain untouched.
        """
        parent = Path(os.path.abspath(os.path.join(
            self.production.event.repository.directory, "C01_offline")))
        directory = None
        try:
            parent.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix=".rift-bootstrap-coinc-", dir=parent))
            output = directory / "coinc.xml"
            command = [os.path.join(environment, "bin", "util_SimInspiralToCoinc.py"),
                       "--sim-xml", os.path.abspath(bootstrap_file), "--output", str(output)]
            result = subprocess.run(command, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, check=False)
            if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
                raise ValueError(str(result.stdout)[-4000:])
            from igwn_ligolw import lsctables, utils
            from RIFT import lalsimutils
            rows = lsctables.SnglInspiralTable.get_table(utils.load_filename(
                str(output), contenthandler=lalsimutils.cthdler))
            if not rows or any(not np.isfinite(row.mass1) or not np.isfinite(row.mass2)
                               or row.mass1 <= 0 or row.mass2 <= 0 for row in rows):
                raise ValueError("bootstrap coincidence has no valid positive-mass detector rows")
        except Exception as error:
            if directory is not None:
                shutil.rmtree(directory)
            raise PipelineException(
                "Native bootstrap coincidence conversion failed; prior input retained: " + str(error),
                production=self.production.name,
            ) from error
        return str(output)

    def _reserve_environment_stage(self):
        """Reserve Asimov's project-local capture directory for this build."""
        event = getattr(self.production.event, "name", None) or "project-analyses"
        analysis = self.production.name
        for name in (event, analysis):
            if not name or name in (".", "..") or Path(name).name != name:
                raise ValueError("Invalid event or analysis name for environment staging")

        root = Path(config.get("project", "root"))
        relative = Path(".asimov", "environments", event, analysis)
        directory = root / relative
        if Path(self._environment_dir()) != directory:
            raise ValueError("Unexpected Asimov environment staging directory")

        # The configured project root is the anchor. Check each existing
        # directory below it before descending to the next component.
        parent = root
        for name in relative.parts[:-1]:
            parent /= name
            parent.mkdir(exist_ok=True)
            if not stat.S_ISDIR(parent.lstat().st_mode):
                raise ValueError("Unsafe Asimov environment staging directory")

        # Asimov opens its output files in write mode. Reserve the whole
        # analysis directory atomically before handing it to the base hook.
        directory.mkdir(mode=0o700)
        return directory

    def _capture_build_environment(self):
        """Require fresh build provenance from the Asimov capture hook."""
        capture_hook = super().before_config
        if not callable(getattr(Pipeline, "_capture_environment", None)):
            capture_hook(dryrun=False)
            return

        filenames = {"metadata": "environment.json", "pip": "environment-pip.txt",
                     "conda": "environment-conda.txt"}
        rundir = Path(self.production.rundir)
        for name in filenames.values():
            if os.path.lexists(rundir / name):
                raise PipelineException(
                    f"Refusing to replace build provenance: {name}",
                    production=self.production.name,
                )

        environment = None
        staged = callable(getattr(Pipeline, "_environment_dir", None))
        try:
            run_identity = rundir.lstat()
            if not stat.S_ISDIR(run_identity.st_mode):
                raise ValueError("Unsafe analysis run directory")
            directory = self._reserve_environment_stage() if staged else rundir
            identity = directory.lstat() if staged else run_identity
            if not stat.S_ISDIR(identity.st_mode):
                raise ValueError("Unsafe Asimov environment staging directory")

            # Preserve any prior receipt until this build owns its destination.
            environment = self.production.meta.setdefault("environment", {})
            environment.pop("files", None)
            environment.pop("captured_at", None)

            # Asimov caches even a timed-out pip freeze. Allow a later build
            # to retry it without discarding successful cached captures.
            from asimov import environment as asimov_environment
            cache = getattr(asimov_environment, "_PACKAGE_CACHE", {})
            for key, packages in list(cache.items()):
                if packages.get("pip_packages") is None:
                    cache.pop(key, None)

            capture_hook(dryrun=False)
            receipt = self.production.meta.get("environment", {})
            files = receipt.get("files", {})
            current_directory = directory.lstat()
            if not (receipt.get("captured_at") is True
                    and isinstance(files, dict)
                    and "metadata" in files
                    and files.keys() & {"pip", "conda"}
                    and files.keys() <= filenames.keys()
                    and stat.S_ISDIR(current_directory.st_mode)
                    and os.path.samestat(identity, current_directory)):
                raise ValueError("Missing or invalid Asimov environment receipt")
            for key, name in filenames.items():
                path = directory / name
                if key not in files:
                    if os.path.lexists(path):
                        raise ValueError("Unreported Asimov environment file")
                    continue
                if not isinstance(files[key], str) or files[key] != str(path):
                    raise ValueError("Unexpected Asimov environment file path")
                recorded = path.lstat()
                if not (stat.S_ISREG(recorded.st_mode)
                        and recorded.st_nlink == 1 and recorded.st_size > 0):
                    raise ValueError("Invalid Asimov environment file")
            if staged:
                receipt["files"] = {key: os.path.abspath(filename) for key, filename in files.items()}
        except (OSError, ValueError, configparser.Error, ImportError) as error:
            self.production.status = "stuck"
            if environment is not None:
                receipt = self.production.meta.get("environment", {})
                receipt.pop("files", None)
                receipt.pop("captured_at", None)
            retry = ("a fresh run directory and unused Asimov environment stage"
                     if staged else "a fresh run directory")
            raise PipelineException(
                "RIFT workflow was generated but environment capture failed. "
                f"Retaining partial output; retry with {retry}.",
                production=self.production.name,
            ) from error

    def _validate_builder_paths(self, ini):
        """Keep the native builder and deferred provenance on the same path."""
        options = self.production.meta.get("scheduler", {}).get("pipeline", {})
        scheduler = self.production.meta.get("scheduler", {})
        bootstrap_paths = ("use-coinc",) if scheduler.get("bootstrap coinc") is True else ()
        if self.bootstrap == "manual" or self._bootstrap_source_requested():
            bootstrap_paths += ("manual-initial-grid",)
        for key in options:
            if any(option.startswith(key.partition("=")[0].replace("_", "-"))
                   for option in ("use-rundir", "use-ini", "help") + bootstrap_paths):
                raise PipelineException(
                    f"scheduler.pipeline.{key} is owned by Asimov and cannot be overridden",
                    production=self.production.name,
                )
        # Parse as the builder does (case-sensitive keys), so a valid INI is
        # never rejected and a parse failure is a PipelineException.
        settings = configparser.ConfigParser(interpolation=None)
        settings.optionxform = str
        try:
            settings.read(ini)
        except configparser.Error as error:
            raise PipelineException(
                f"Unable to read INI {ini}: {error}",
                production=self.production.name,
            ) from error
        if settings.has_section("rift-pseudo-pipe"):
            for key in settings["rift-pseudo-pipe"]:
                if key.replace("_", "-") in ("use-rundir", "use-ini") + bootstrap_paths:
                    raise PipelineException(
                        f"INI {key} is owned by Asimov and cannot be overridden",
                        production=self.production.name,
                    )

    def before_config(self, dryrun=False):
        """
        - Convert the text-based PSD to an XML psd if the xml doesn't exist already.
        - Find bilby ini file (needed for calmarg)
        - Find all-event priors and copy to production, overwriting
        """
        # Defer provenance until the native builder succeeds. Asimov 0.8.0
        # also creates rundir during capture, which the builder must own.
        self._require_fresh_rundir(dryrun=dryrun)

        event = self.production.event
        category = config.get("general", "calibration_directory")
        if not dryrun:
            self._prepare_frame_caches()
        # XML PSDs
        self.logger.info("Checking for XML format PSDs")
        if len(self._get_psds("xml")) == 0 and "psds" in self.production.meta:
            self.logger.info("Did not find XML format PSDs")
            project_dir = Path.cwd()
            repository_dir = Path(event.repository.directory)
            if not repository_dir.is_absolute():
                repository_dir = (project_dir / repository_dir).resolve()
            for ifo in self.production.meta["interferometers"]:
                with set_directory(f"{event.work_dir}"):
                    sample = self.production.meta["likelihood"]["sample rate"]
                    self.logger.info(f"Converting {ifo} {sample}-Hz PSD to XML")
                    asset = self._convert_psd(
                        self.production.meta["psds"][sample][ifo], ifo, dryrun=dryrun
                    )
                if dryrun:
                    continue
                self.logger.info(f"Conversion complete as {asset}")
                git_location = os.path.join(category, "psds")
                saveloc = os.path.join(
                    git_location, str(sample), f"psd_{ifo}.xml.gz"
                )
                # EventRepo paths may be relative to the Asimov project.  Add
                # the converted file after leaving the event work directory so
                # it cannot be nested beneath that directory accidentally.
                with set_directory(project_dir):
                    event.repository.add_file(
                        asset,
                        saveloc,
                        commit_message=f"Added the xml format PSD for {ifo}.",
                    )
                xml_psds = getattr(self.production, "xml_psds", None)
                if isinstance(xml_psds, dict):
                    xml_psds[ifo] = str(repository_dir / saveloc)
                self.logger.info(f"Saved at {saveloc}")
        # calmarg: find bilby ini file if needed
        self.logger.info(" About to check for calmarg ")
        if self._stage_calibration():
            self._configure_staged_calibration()
        elif 'likelihood' in self.production.meta['sampler']:
                if 'calibration' in self.production.meta['sampler']['likelihood']:
                    if 'sample' in self.production.meta['sampler']['likelihood']['calibration'] and not('bilby ini file' in self.production.meta['sampler']['likelihood']['calibration']):
                        
                        self.logger.info(" RIFT calmarg: checking for bilby production to provide ini file (assume compatible)")
                        config_files = self.production.event.repository.find_prods(self.production.name, self.category) # finds location of the config file, in full path, BUT for this thing!
                        config_file_dir = os.path.split(config_files[0])[0]
                        import sys, glob
#                        print(config_files,config_file_dir,file=sys.stderr)
                        bilby_ini_list = glob.glob(config_file_dir+"/*bilby*ini")
                        # check that files have nonzero length !  Failure mode in past
                        bilby_ini_list = [fname for fname in list(bilby_ini_list) if os.path.getsize(fname)>0 ]
                        if len(bilby_ini_list) ==0:
                            raise PipelineException(" Cannot find bilby ini file needed to prepare RIFT calmarg postprocessing - try again or fix dependencies ",production=self.production.name)
                        bilby_ini = bilby_ini_list[0]
#                        print(bilby_ini, file=sys.stderr)
                        self.logger.info(" RIFT calmarg: found ini file {} ".format(bilby_ini))
                        self.production.meta['sampler']['likelihood']['calibration']['bilby ini file'] = bilby_ini
        # general: check for global priors. Note this SHOULD not be needed, but peconfigurator seems to create defaults that override the per-event settings
        # self.logger.info(" Priors: check global for event ")
        # if hasattr(self.production.event,'priors'):
        #     # issue: global priors may be overridden by accidental bug/issue with asimov setup
        #     #            import sys
        #     #            print(self.production.event['priors'],file=sys.stderr)
        if 'use global priors' in self.production.meta['scheduler']: # only do override if specifically requiested, so we can correctly make local settings a priority
                 self.logger.info(" Updating priors using global event info, likely from peconfigurator - workaround due to weird ledger defaults: {} ".format(self.production.event.meta['priors']))
                 self.production.meta['priors'] = self.production.event.meta['priors']  # where peconfigurator puts its crap

                    
    @my_auth_decorator
    def build_dag(self, user=None, dryrun=False):
        """
        Construct a DAG file in order to submit a production to the
        condor scheduler using util_RIFT_pseudo_pipe.py

        Parameters
        ----------
        user : str
           The user accounting tag which should be used to run the job.
        dryrun: bool
           If set to true the commands will not be run, but will be printed to standard output. Defaults to False.

        Raises
        ------
        PipelineException
           Raised if the construction of the DAG fails.

        Notes
        -----

        In order to assemble the pipeline the RIFT runner requires additional
        production metadata: at least the l_max value.
        An example RIFT production specification would then look something like:

        ::

           - Prod3:
               rundir: tests/tmp/s000000xx/Prod3
               pipeline: rift
               waveform:
                  approximant: IMRPhenomPv3
               lmax: 2
               cip jobs: 5 # This is optional, and will default to 3
               bootstrap: Prod1
               bootstrap fmin: 20
               needs:
                 - Prod1
               comment: RIFT production run.
               status: ready


        """
        self._require_fresh_rundir(dryrun=dryrun)
        bootstrap_coinc = self._bootstrap_coinc_requested()
        self.before_build()
        cwd = os.getcwd()
        if self.production.event.repository:
            self.logger.info("Checking for existence of coinc file in event repository")
            try:
                coinc_file = self.production.get_coincfile()
                calibration = config.get("general", "calibration_directory")
                coinc_file = os.path.abspath(coinc_file)
                self.logger.info(f"Coinc found at {coinc_file}")
            except HTTPError:
                print(
                    "Unable to download the coinc file because it was not possible to connect to GraceDB"
                )
                self.logger.warning(
                    "Could not download a coinc file for this event; could not connect to GraceDB."
                )
                coinc_file = None
            except ValueError:
                self.logger.warning(
                    "Could not download a coinc file for this event as no GraceDB ID was supplied."
                )
                coinc_file = None
            try:
                ini = self.production.get_configuration().ini_loc
                calibration = config.get("general", "calibration_directory")
                self.logger.info(f"Using the {calibration} calibration")
                ini = os.path.join(
                    self.production.event.repository.directory, calibration, ini
                )
                ini = os.path.abspath(ini)
            except ValueError:
                print(
                    "Unable to find the configuration file. Have you run `$ asimov manage build` yet?"
                )
                ini = "INI MISSING"
        else:
            ini = "INI MISSING"
            coinc_file = os.path.join(cwd, "coinc.xml")

        self._validate_builder_paths(ini)

        if not self.production.get_meta("user"):
            self.production.set_meta("user", config.get("condor", "user"))
        build_env = self._scheduler_environment()

        try:
            calibration = config.get("general", "calibration")
        except configparser.NoOptionError:
            calibration = "C01"

        try:
            approximant = self.production.meta["waveform"]["approximant"]
        except KeyError:
            self.logger.error(
                "Could not find a waveform approximant specified for this job."
            )

        if self.production.rundir:
            rundir = os.path.abspath(self.production.rundir)
        else:
            rundir = os.path.join(
                os.path.expanduser("~"),
                self.production.event.name,
                self.production.name,
            )
            self.production.rundir = rundir

        # lmax = self.production.meta['priors']['amp order']

        my_env = config.get("pipelines", "environment")
        try:
            new_env = config.get("rift","environment")
        except:
            new_env = my_env
        my_env = new_env
        command = [
            os.path.join(
                my_env,
                "bin",
                "util_RIFT_pseudo_pipe.py",
            ),
        ]
        if "non-spin" in self.production.meta["waveform"]:
            if self.production.meta["waveform"]["non-spin"]:
                command += ["--assume-nospin"]

        # Legacy bootstrap=manual selects a supplied read-only grid. Native
        # posterior conversion below replaces this binding with private input.
        bootstrap_file = os.path.abspath(os.path.join(
            self.production.event.repository.directory, "C01_offline",
            f"{self.production.name}_bootstrap.xml.gz")) if self.production.event.repository else os.path.abspath(
                f"{self.production.name}_bootstrap.xml.gz")
        # Generate initial samples, based on previous PE results (or an
        # explicitly-specified posterior, via scheduler: bootstrap file:)
        if self._bootstrap_source_requested():
            # get posterior file
            posterior_file = self._find_posterior()
            if not posterior_file:
                raise PipelineException(
                    "Native generation requires a resolved bootstrap source",
                    production=self.production.name,
                )
            self.logger.info("  Bootstrap requested, attempting with file {}".format(posterior_file) )                        
            if posterior_file:
                # convert posterior samples to temp location
                bootstrap_file = os.path.join(
                        self.production.event.repository.directory,
                        "C01_offline",
                        f"{self.production.name}_bootstrap.xml.gz",
                    )
                if dryrun:
                    bootstrap_file = os.path.abspath(os.path.join(
                        self.production.event.repository.directory, "C01_offline",
                        "<new-private-bootstrap-grid>", "grid.xml.gz"))
                if not dryrun:
                    # Converter outputs are private from the start: competing
                    # builds cannot truncate or replace each other's inputs.
                    parent = Path(bootstrap_file).resolve().parent
                    parent.mkdir(parents=True, exist_ok=True)
                    directory = tempfile.mkdtemp(prefix=".rift-bootstrap-grid-", dir=parent)
                    bootstrap_file = str(Path(directory) / "grid.xml.gz")
                bootstrap_file_ascii = str(bootstrap_file) + "_ascii"
                if not dryrun:
                    self._convert_bootstrap_grid(posterior_file, bootstrap_file, bootstrap_file_ascii)
                self.bootstrap="manual"
                # as needed, parse bootstrap file for signal
                if not dryrun and 'bootstrap amplitude' in self.production.meta['scheduler']:
                           dat = np.genfromtxt(bootstrap_file_ascii,names=True)
                           if 'lnL' in dat.dtype.names: # remember, cast to RIFT format ! name change !
                               if np.max(dat['lnL']) >   500:   # threshold,
                                   command +=[ "--internal-ile-force-adapt-all"]   # force 

                if bootstrap_coinc:
                    if dryrun:
                        coinc_file = os.path.abspath(os.path.join(
                            self.production.event.repository.directory, "C01_offline",
                            "<new-private-bootstrap-input>", "coinc.xml"))
                        self.logger.info("Dry run: generate private bootstrap grid and coincidence input")
                    else:
                        coinc_file = self._convert_bootstrap_coinc(bootstrap_file, my_env)

        # Bind only after native bootstrap has selected its final input. The
        # builder runs from event.work_dir, so the chosen path must be absolute.
        if coinc_file:
            command += ["--use-coinc", os.path.abspath(coinc_file)]

        command += [
            "--calibration",
            f"{calibration}",
            "--approx",
            f"{approximant}",
            "--use-rundir",
            rundir,
            "--ile-force-gpu",
            "--use-ini",
            ini,
        ]

        if "pipeline" in self.production.meta["scheduler"]:
            # ini file specifications
            for key in self.production.meta["scheduler"]["pipeline"].keys():
                value = self.production.meta["scheduler"]["pipeline"][f"{key}"]
                if value is True or value in ("True", "true"):
                    command += [f"--{key}"]
                elif value is False or value in ("False", "false"):
                    pass
                else:
                    command += [f"--{key}={value}"]

        # If a starting frequency is specified, add it
        if "start-frequency" in self.production.meta:
            command += ["--fmin-template", self.production.quality["start-frequency"]]

        # Placeholder LI grid bootstrapping; conditional on it existing and location specification

        if self.bootstrap:
            if self.bootstrap == "manual":
                # Use the exact invocation-private grid selected above.
                bootstrap_file = os.path.abspath(bootstrap_file)
                if not dryrun and not os.path.isfile(bootstrap_file):
                    raise PipelineException(
                        "Manual bootstrap grid is missing: " + bootstrap_file,
                        production=self.production.name,
                    )
            else:
                raise PipelineException(
                    f"Unable to find the bootstrapping production for {self.production.name}.",
                    issue=getattr(self.production.event, "issue_object", None),
                    production=self.production.name,
                )

            command += ["--manual-initial-grid", bootstrap_file, "--manual-initial-grid-supplements"]

        if "scheduler" in self.production.meta:
            if "osg" in self.production.meta["scheduler"]:
                if self.production.meta["scheduler"]["osg"]:
                    command += ["--use-osg-file-transfer"]

#        print(" ".join(command))
        if dryrun:
            print(" ".join(command))

        else:
            self.logger.info(" ".join(command))

            project_cwd = os.getcwd()
            with set_directory(self.production.event.work_dir):
                pipe = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=build_env
                )
                out, err = pipe.communicate()
                # very large amount of information for asimov log !
                self.logger.info(out)
                if pipe.returncode != 0:
                    self.production.status = "stuck"
                    if hasattr(self.production.event, "issue_object"):
                        self.logger.info(out) #, production=self.production)
                        self.logger.error(err) #, production=self.production)
                        raise PipelineException(
                            f"DAG file could not be created.\n{command}\n{out}\n\n{err}",
                            issue=self.production.event.issue_object,
                            production=self.production.name,
                        )
                    else:
                        self.logger.info(out) #, production=self.production)
                        self.logger.error(err) #, production=self.production)
                        raise PipelineException(
                            f"DAG file could not be created.\n{command}\n{out}\n\n{err}",
                            production=self.production.name,
                        )
                else:
                    dagfile = os.path.join(rundir,'marginalize_intrinsic_parameters_BasicIterationWorkflow.dag')
                    if not (os.path.isfile(dagfile) and not os.path.islink(dagfile)
                            and os.path.getsize(dagfile) > 0):
                        self.production.status = "stuck"
                        self.logger.info(out) #, production=self.production)
                        self.logger.error(err) # , production=self.production)
                        raise PipelineException(f"DAG file could not be created.\n{command}\n{out}\n\n{err}",
                            production=self.production.name,
                        )
                    # Capture only after a successful build. Asimov can resolve
                    # a relative project root from the caller's working directory.
                    with set_directory(project_cwd):
                        self._check_staged_calibration(bind=True)
                        self._capture_build_environment()
                    if self.production.event.repository:
                        # with set_directory(os.path.abspath(self.production.rundir)):
                        self._stage_xml_psds(rundir=rundir)

                        # os.system("cat *_local.cache > local.cache")

                        if hasattr(self.production.event, "issue_object"):
                            return PipelineLogger(
                                message=out,
                                issue=self.production.event.issue_object,
                                production=self.production.name,
                            )
                        else:
                            return PipelineLogger(
                                message=out, production=self.production.name
                            )

    def _stage_xml_psds(self, dryrun=False, rundir=None):
        """Stage exact XML PSD bytes where the generated workers expect them."""
        rundir = Path(rundir if rundir is not None else self.production.rundir).resolve()
        for psdfile in self._get_psds("xml"):
            source = Path(psdfile).resolve()
            ifo = self._detector_for_psd(psdfile)
            # Retain the repository basename alias used by existing consumers.
            for target in dict.fromkeys([rundir / f"{ifo}-psd.xml.gz", rundir / source.name]):
                if dryrun:
                    print(f"cp {source} {target}")
                elif source != target:
                    shutil.copy2(source, target)

    def submit_dag(self, dryrun=False):
        """
        Submit a DAG file to the condor cluster (using the RIFT dag name).
        This is an overwrite of the near identical parent function submit_dag()

        Parameters
        ----------
        category : str, optional
           The category of the job.
           Defaults to "C01_offline".
        production : str
           The production name.

        Returns
        -------
        int
           The cluster ID assigned to the running DAG file.
        PipelineLogger
           The pipeline logger message.

        Raises
        ------
        PipelineException
           This will be raised if the pipeline fails to submit the job.
        """
        if not dryrun:
            self.before_submit()

        command = [
            "condor_submit_dag",
            "-batch-name",
            f"rift/{self.production.event.name}/{self.production.name}",
            "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag",
        ]
        priority = self.production.meta.get("scheduler", {}).get("priority")
        if priority is not None:
            if isinstance(priority, bool) or not re.fullmatch(r"-?\d+", str(priority)):
                raise ValueError("scheduler.priority must be an integer")
            command[1:1] = ["-priority", str(int(priority))]
        if dryrun:
            self._stage_xml_psds(dryrun=True)
            print("")
            print(" ".join(command))
        else:
            self._stage_xml_psds()
            self._check_staged_calibration()
            submit_env = self._scheduler_environment()

            try:
                with set_directory(self.production.rundir):

                    dagman = subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=submit_env
                    )
                    self.logger.info(command) #, production=self.production)
            except FileNotFoundError as exception:
                raise PipelineException(
                    "It looks like condor isn't installed on this system.\n"
                    f"""I wanted to run {" ".join(command)}."""
                ) from exception

            stdout, stderr = dagman.communicate()

            receipt = re.search(r"submitted to cluster ([0-9]+)\b", str(stdout))
            if dagman.returncode == 0 and receipt:
                cluster = receipt.group(1)
                self.production.status = "running"
                self.production.job_id = int(cluster)
                return cluster, PipelineLogger(stdout)
            else:
                raise PipelineException(
                    f"The DAG file could not be submitted.\n\n{stdout}\n\n{stderr}",
                    issue=getattr(self.production.event, "issue_object", None),
                    production=self.production.name,
                )

    def html(self):
        """Return the HTML representation of this pipeline."""
        pages_dir = os.path.join(
            self.production.event.name, self.production.name, "pesummary"
        )
        out = ""
        if self.production.status in {"uploaded"}:
            out += """<div class="asimov-pipeline">"""
            out += f"""<p><a href="{pages_dir}/home.html">Summary Pages</a></p>"""
            out += f"""<img height=200 src="{pages_dir}/plots/{self.production.name}_psd_plot.png"</src>"""
            out += f"""<img height=200 src="{pages_dir}/plots/{self.production.name}_waveform_time_domain.png"</src>"""

            out += """</div>"""

        return out

    def resurrect(self):
        """
        Attempt to ressurrect a failed job.
        """
        try:
            count = self.production.meta["resurrections"]
        except KeyError:
            count = 0
        count = len(
            glob.glob(
                os.path.join(
                    self.production.rundir,
                    "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag.rescue*",
                )
            )
        )
        # check if dagman.out  newer than rescue - job has not really died? Prevent superfluous restarts!
        time_mod_out = os.path.getmtime(                os.path.join(
                    self.production.rundir,
                    "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag.dagman.out",
                ))
        if count > 0:
            last_rescue =        glob.glob(
                os.path.join(
                    self.production.rundir,
                    "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag.rescue*",
                )
                )
            last_rescue.sort()
            last_rescue =last_rescue[-1]
            time_mod_rescue = os.path.getmtime(last_rescue)
        else:
            time_mod_rescue = time_mod_out - 100  # no rescues
        if count < 100 and (time_mod_out > time_mod_rescue+300): # some buffer in seconds for file i/o. Note this time can be LONG.
            print("   ... probably still going, leaving it alone ")
            return None
        if "allow resurrect" in self.production.meta:
            count = 0
        if (count < 900) and (
            len(
                glob.glob(
                    os.path.join(
                        self.production.rundir,
                        "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag.rescue*",
                    )
                )
            )
            > 0
        ):
            count += 1
            # os.system("cat *_local.cache > local.cache")
            self.submit_dag()
        elif count ==0:
            # user has most likely intervened, deleted al the rescue files, and we are about to start new, OR we have 'allow resurrect'
            print( "    - starting rift from scratch ? ")
            self.submit_dag()
        else:
            raise PipelineException(
                "This job was resurrected too many times.",
                issue=getattr(self.production.event, "issue_object", None),
                production=self.production.name,
            )

    def collect_logs(self):
        """
        Collect all of the log files which have been produced by this production and
        return their contents as a dictionary.
        """
        # ASIMOV 0.8 provides bounded tail collection and honours
        # ``log_patterns``. Delegate to it when available. The fallback
        # retains compatibility with the 0.5/0.7 series without allowing a
        # large scheduler log to exhaust the monitor process.
        if hasattr(Pipeline, "log_patterns"):
            return super().collect_logs()

        logs = []
        for pattern in self.log_patterns:
            logs.extend(glob.glob(os.path.join(self.production.rundir, pattern)))
        messages = {}
        for log in logs:
            if not os.path.isfile(log):
                continue
            try:
                with open(log, "rb") as log_f:
                    log_f.seek(0, os.SEEK_END)
                    size = log_f.tell()
                    log_f.seek(max(0, size - self._MAX_LEGACY_LOG_BYTES))
                    message = log_f.read().decode("utf-8", errors="replace")
            except OSError as e:
                message = f"[Could not read log file: {e}]"
            messages[os.path.basename(log)] = message
        return messages

    def detect_completion(self):
        """
        Check for the production of the posterior file to signal that the job has completed.
        """
        # check if calmarg requested -- different filename
        calmarg_requested = False
        if 'likelihood' in self.production.meta['sampler']:
            if 'calibration' in self.production.meta['sampler']['likelihood']:
                calmarg_requested = self.production.meta['sampler']['likelihood']['calibration']['sample']
        fname_last = "extrinsic_posterior_samples.dat"
        if calmarg_requested:
            fname_last = 'reweighted_posterior_samples.dat'

        results_dir = glob.glob(f"{self.production.rundir}")
        if len(results_dir) > 0:  # dynesty_merge_result.json
            if (
                len(
                    glob.glob(
                        os.path.join(results_dir[0], fname_last)
                    )
                )
                > 0
            ):
                return True
            else:
                return False
        else:
            return False

    def collect_assets(self,absolute=False):
        """
        Gather result assets for downstream ASIMOV/PESummary analyses.

        ``samples`` is always a list, including calibration-reweighted output.
        Consumers which run outside the RIFT working directory should request
        absolute paths.
        """
        if absolute:
            rundir = os.path.abspath(self.production.rundir)
        else:
            rundir = self.production.rundir
        rift_all_lnL = os.path.join(rundir, 'all.net')
        samples_raw = os.path.join(rundir,'extrinsic_posterior_samples.dat')
        dict_out = {
            "samples": self.samples(absolute=absolute),
            "lnL_marg": rift_all_lnL,
            "samples_raw": samples_raw,
            "provenance": {
                "pipeline": "rift",
                "event": self.production.event.name,
                "analysis": self.production.name,
            },
        }
        rewt_file_name  = os.path.join(rundir,'reweighted_posterior_samples.dat')
        if os.path.exists(rewt_file_name):
            dict_out['samples_calmarg'] = rewt_file_name
            dict_out['samples'] = [rewt_file_name]

        try:
            ini = self.production.get_configuration().ini_loc
            if not os.path.isabs(ini):
                ini = os.path.join(
                    self.production.event.repository.directory,
                    self.category,
                    ini,
                )
            dict_out["config"] = os.path.abspath(ini) if absolute else ini
        except (AttributeError, IndexError, TypeError, ValueError):
            self.logger.warning("RIFT configuration asset is not available")

        psds = self._get_psds("ascii")
        if psds:
            dict_out["psds"] = {
                ifo: (os.path.abspath(path) if os.path.isabs(path) else
                      os.path.abspath(os.path.join(
                          self.production.event.repository.directory, path)))
                if absolute else path
                for ifo, path in psds.items()
            }

        calibration = self.production.meta.get("data", {}).get("calibration", {})
        if calibration:
            dict_out["calibration"] = {
                ifo: (os.path.abspath(path) if os.path.isabs(path) else
                      os.path.abspath(os.path.join(
                          self.production.event.repository.directory, path)))
                if absolute else path
                for ifo, path in calibration.items()
            }

        if dict_out["samples"] and "config" in dict_out:
            dict_out["asset_contract"] = "rift-assets/v1"
        else:
            self.logger.warning(
                "RIFT assets are incomplete; not advertising rift-assets/v1")

        return dict_out


    def samples(self, absolute=False):
        """
        Collect the combined samples file for PESummary.
        """

        if absolute:
            rundir = os.path.abspath(self.production.rundir)
        else:
            rundir = self.production.rundir
        samples =  glob.glob(os.path.join(rundir, "extrinsic_posterior_samples.dat"))
        rewt_file_name  = os.path.join(rundir,'reweighted_posterior_samples.dat')
        if os.path.exists(rewt_file_name):
            return glob.glob(rewt_file_name)
        return samples
