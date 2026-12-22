"""What a ledger run takes from a pseudo_pipe run directory, and what it refuses.

A ledger run needs the ILE argument line, the prior box and the grid header.  The prior
is read from the last line of `args_cip_list.txt`: the line that defines the reported
posterior of a conventional run.  Only the configuration of `space.py` is implemented,
so every option on that line must be one known not to change the prior, and anything
else is refused by name.
"""
import re
import shlex

from .engine import check_ile_arguments
from .space import GRID_COLUMNS, TIDAL_COLUMNS, TIDAL_GRID_COLUMNS, Box

# Options of the final CIP line that leave the target prior alone, with their value counts.
CIP_INERT = {
    "--lnL-protect-overflow": 0, "--no-plots": 0, "--fit-method": 1, "--n-output-samples": 1, "--n-eff": 1,
    "--n-max": 1, "--fail-unless-n-eff": 1, "--sampler-method": 1, "--posterior-unique-draw": 0,
    "--eccentricity-prior": 1, "--lnL-offset": 1, "--cap-points": 1, "--n-step": 1, "--no-adapt-parameter": 1,
    "--internal-use-lnL": 0, "--internal-correlate-parameters": 1, "--fit-save-gp": 1, "--fname-output-samples": 1,
    "--fname-output-integral": 1, "--verbose": 0, "--lnL-shift-prevent-overflow": 1, "--sigma-cut": 1,
    "--pool-size": 1, "--rf-n-estimators": 1, "--fit-uncertainty-added": 0, "--no-downselect": 0,
    "--internal-n-comp": 1, "--tripwire-fraction": 1,
}
CIP_PRIOR = {"--mc-range": 1, "--eta-range": 1, "--chi-max": 1, "--chi-small-max": 1, "--use-precessing": 0,
             "--input-tides": 0, "--lambda-min": 1, "--lambda-max": 1, "--lambda-small-max": 1,
             "--lambda1-range": 1, "--lambda2-range": 1,
             "--parameter": 1, "--parameter-implied": 1, "--parameter-nofit": 1,
             "--downselect-parameter": 1, "--downselect-parameter-range": 1}
POLAR_SPINS = {"chi1", "chi2", "cos_theta1", "cos_theta2", "phi1", "phi2"}
TIDAL_SAMPLE = set(TIDAL_COLUMNS)
def read_args_line(path, which=-1):
    """Tokens of one line of an args file, without the leading iteration-count field."""
    lines = [x.strip() for x in open(path) if x.strip()]
    if not lines:
        raise SystemExit("ledger run: %s is empty" % path)
    tokens = shlex.split(lines[which])
    return tokens[1:] if tokens and not tokens[0].startswith("-") else tokens


def _options(tokens):
    """[(option, [values])] of a token list."""
    out = []
    for t in tokens:
        if t.startswith("--"):
            out.append((t.split("=", 1)[0], [t.split("=", 1)[1]] if "=" in t else []))
        elif out:
            out[-1][1].append(t)
        else:
            raise SystemExit("ledger run: stray argument %r" % t)
    return out


def _pair(text):
    vals = [float(x) for x in re.sub(r"[\[\]\s]", "", text).split(",")]
    if len(vals) != 2:
        raise SystemExit("ledger run: expected a [low,high] pair, got %r" % text)
    return vals


def box_from_cip_tokens(tokens):
    """The prior box of a final CIP line, or SystemExit naming what is not supported."""
    seen, params, down = {}, {"--parameter": [], "--parameter-implied": [], "--parameter-nofit": []}, []
    refused = []
    for opt, vals in _options(tokens):
        if opt in params:
            params[opt] += vals
        elif opt in ("--downselect-parameter", "--downselect-parameter-range"):
            down += vals
        elif opt in CIP_PRIOR:
            seen[opt] = vals
        elif opt not in CIP_INERT:
            refused.append(opt)
    if refused:
        raise SystemExit("ledger run: the final posterior arguments carry options this stage does not implement: %s. "
                         "It supports one prior (see RIFT/ledger/space.py) and refuses the rest." % ", ".join(sorted(set(refused))))
    for need in ("--mc-range", "--eta-range", "--use-precessing"):
        if need not in seen:
            raise SystemExit("ledger run: the final posterior arguments lack %s" % need)
    sampled = set(params["--parameter"] + params["--parameter-nofit"])
    tidal_sampled = sampled & TIDAL_SAMPLE
    non_tidal = sampled - tidal_sampled
    if not {"mc", "delta_mc"} <= non_tidal or not POLAR_SPINS <= non_tidal or non_tidal - POLAR_SPINS - {"mc", "delta_mc"}:
        raise SystemExit("ledger run: the final posterior line must sample mc, delta_mc and the polar spin "
                         "coordinates %s (uniform magnitude, isotropic), optionally with %s; it samples %s"
                         % (sorted(POLAR_SPINS), sorted(TIDAL_SAMPLE), sorted(sampled)))
    def _opt_val(opt):
        vals = seen.get(opt)
        if not vals:
            raise SystemExit("ledger run: option %s requires a value" % opt)
        return vals[0]

    chi_max = float(_opt_val("--chi-max")) if "--chi-max" in seen else 1.0
    if "--chi-small-max" in seen and float(_opt_val("--chi-small-max")) != chi_max:
        raise SystemExit("ledger run: --chi-small-max differs from --chi-max")
    l1_range = l2_range = None
    has_tidal_opt = bool(tidal_sampled or "--lambda1-range" in seen or "--lambda2-range" in seen)
    if has_tidal_opt:
        lam_min = float(_opt_val("--lambda-min")) if "--lambda-min" in seen else 0.01
        lam_max = float(_opt_val("--lambda-max")) if "--lambda-max" in seen else 4000.0
        if "--lambda1-range" in seen:
            l1_range = tuple(_pair(_opt_val("--lambda1-range")))
        elif "lambda1" in tidal_sampled:
            l1_range = (lam_min, lam_max)
        else:
            l1_range = (0.0, 0.0)
        if "--lambda2-range" in seen:
            l2_range = tuple(_pair(_opt_val("--lambda2-range")))
        elif "lambda2" in tidal_sampled:
            l2_hi = float(_opt_val("--lambda-small-max")) if "--lambda-small-max" in seen else lam_max
            l2_range = (lam_min, l2_hi)
        else:
            l2_range = (0.0, 0.0)
    box = Box(_pair(_opt_val("--mc-range")), _pair(_opt_val("--eta-range")), chi_max,
              lambda1_range=l1_range, lambda2_range=l2_range)
    # a downselect is a cut on the prior support; accept it only where it cannot bind
    eta_lo = box.eta_range[0]
    m_lo = 0.5 * box.mc_range[0] * eta_lo ** -0.6 * (1 - box.delta_max)      # smallest m2 in the box
    m_hi = 0.5 * box.mc_range[1] * eta_lo ** -0.6 * (1 + box.delta_max)      # largest m1
    for name, rng in zip(down[0::2], down[1::2]):
        lo, hi = _pair(rng)
        if name not in ("m1", "m2") or lo > m_lo or hi < m_hi:
            raise SystemExit("ledger run: --downselect-parameter %s %s cuts the prior box; not implemented" % (name, rng))
    return box


def check_ile_tokens(tokens, ile_exe=None):
    """Refuse ILE arguments the engine cannot honour (engine.check_ile_arguments).
    Returns the ln L offset of the run."""
    try:
        opts = check_ile_arguments(tokens, ile_exe)
    except SystemExit as exc:
        raise SystemExit(str(exc).replace("ledger engine:", "ledger run:"))
    return float(opts.get("--manual-logarithm-offset", ["0"])[0])


def replace_option(tokens, option, value):
    """Tokens with `option VALUE` set to value (appended when absent)."""
    out, n, found = [], 0, False
    while n < len(tokens):
        if tokens[n] == option:
            out += [option, str(value)]
            n += 2
            found = True
        elif tokens[n].startswith(option + "="):
            out.append("%s=%s" % (option, value))
            n += 1
            found = True
        else:
            out.append(tokens[n])
            n += 1
    return out if found else out + [option, str(value)]


def grid_header(path, box=None):
    """Header lines of a hyperpipeline grid, or a synthesized header for BasicIteration when
    `path` is None.  Checked against the supported (8- or 10-column) grid columns."""
    expected = list(box.grid_columns) if box is not None else None
    if path is None:
        cols = expected if expected is not None else list(GRID_COLUMNS)
        return ["# RIFT_HYPERPIPELINE_V1", "# lnL sigma_lnL " + " ".join(cols)]
    head = []
    for line in open(path):
        if not line.startswith("#"):
            break
        head.append(line.rstrip("\n"))
    if not head or head[0].strip() != "# RIFT_HYPERPIPELINE_V1":
        raise SystemExit("ledger run: %s is not a hyperpipeline grid (build with --pipeline-builder Hyperpipe)" % path)
    cols = head[-1].split()[1:]
    valid = ([["lnL", "sigma_lnL"] + expected] if expected is not None
             else [["lnL", "sigma_lnL"] + list(GRID_COLUMNS), ["lnL", "sigma_lnL"] + list(TIDAL_GRID_COLUMNS)])
    if cols not in valid:
        want = expected if expected is not None else list(GRID_COLUMNS)
        raise SystemExit("ledger run: grid columns %r are not the supported set %s"
                         % (head[-1], " ".join(want)))
    return head


def resolve_ledger_run_args(raw_args="", add_extrinsic=False, use_osg=False, pilots=1, default_extrinsic_draws=4):
    """Resolve transport and extra rift-run tokens for pseudo_pipe --ledger-run.

    Returns ``(transport, tokens)`` where ``transport`` is one of ``inproc``, ``spool``,
    or ``ospool`` and ``tokens`` is the list of extra CLI arguments to pass to ``rift-run``.
    When ``add_extrinsic`` or ``use_osg`` is active, selects ``cupy-noloop-2dsky`` by default
    if no ``--resident-backend`` is supplied, and refuses incompatible explicit backends.
    """
    tokens = shlex.split(raw_args or "")
    parsed = dict(_options(tokens))

    def _one(opt):
        if opt not in parsed:
            return None
        if not parsed[opt]:
            raise SystemExit("pseudo_pipe: --ledger-run-args option %s requires a value" % opt)
        return parsed[opt][0]

    backend = _one("--resident-backend")
    sky_prop = _one("--resident-sky-proposal")
    if add_extrinsic:
        if backend is not None and not str(backend).startswith("cupy"):
            raise SystemExit(
                "pseudo_pipe: --ledger-run with --add-extrinsic requires a CuPy resident backend "
                "(got --resident-backend %s)" % backend)
        if sky_prop == "none":
            raise SystemExit(
                "pseudo_pipe: --ledger-run with --add-extrinsic cannot use --resident-sky-proposal none")
        if backend is None:
            tokens = ["--resident-backend", "cupy-noloop-2dsky"] + tokens
            backend = "cupy-noloop-2dsky"
        if "--resident-extrinsic-draws" not in parsed:
            tokens = tokens + ["--resident-extrinsic-draws", str(int(default_extrinsic_draws))]
        else:
            _one("--resident-extrinsic-draws")
        set_vals = [v for opt, vals in _options(tokens) if opt == "--set" for v in vals]
        extr_sets = [kv.split("=", 1)[1].strip().lower() for kv in set_vals if kv.startswith("extrinsic_required=")]
        if any(v in ("0", "false", "no", "off") for v in extr_sets):
            raise SystemExit("pseudo_pipe: --add-extrinsic cannot be combined with --set extrinsic_required=false")
        if not use_osg and not extr_sets:
            tokens = tokens + ["--set", "extrinsic_required=true"]
    if use_osg:
        if backend == "none":
            raise SystemExit("pseudo_pipe: --ledger-run with --use-osg requires a resident backend")
        if backend is None:
            tokens = ["--resident-backend", "cupy-noloop-2dsky"] + tokens
        transport = "ospool"
    else:
        transport = "inproc" if int(pilots) == 1 else "spool"
    return transport, tokens


def write_basic_ledger_workflow(
        work_dir, ile_args_file, prior_args_file, ile_exe, pilots=1, raw_args="",
        add_extrinsic=False, use_osg=False, request_memory=4000, request_disk="8G",
        request_gpu=True, retries=3, grid_template=None, singularity_image=None,
        accounting_group=None, accounting_group_user=None, pools=None, flock_local=None,
        avoid_hosts=None, rift_run_exe=None):
    """Write a BasicIteration-compatible HTCondor DAG and submit file(s) for --ledger-run.

    For non-OSG runs, writes ``ledger_run.sub`` and
    ``marginalize_intrinsic_parameters_BasicIterationWorkflow.dag``.  For ``use_osg=True``,
    initializes ``ledger/`` and delegates to ``ospool.write_submit`` (supporting
    ``family.yaml`` manifests and IGWN ClassAds), then writes the DAG referencing
    ``station.sub`` and ``pilot.sub``.
    """
    import os
    import shutil
    import sys

    work_dir = os.path.abspath(work_dir)
    ledger_dir = os.path.join(work_dir, "ledger")
    log_dir = os.path.join(work_dir, "ledger_logs")
    os.makedirs(log_dir, exist_ok=True)
    transport, extra_tokens = resolve_ledger_run_args(
        raw_args, add_extrinsic=add_extrinsic, use_osg=use_osg, pilots=pilots)
    exe = rift_run_exe or shutil.which("rift-run") or "rift-run"
    dag_path = os.path.join(work_dir, "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag")

    if use_osg:
        import json
        from . import controller, ospool
        from .backends import engine_settings
        from .backends._cpu_precompute import unapplied_ile_options

        box = box_from_cip_tokens(read_args_line(prior_args_file))
        header = grid_header(grid_template, box=box)
        ile_tokens = read_args_line(ile_args_file)
        lnl_offset = check_ile_tokens(ile_tokens, ile_exe)
        parsed = dict(_options(extra_tokens))
        allowed_osg_opts = {
            "--resident-backend", "--resident-sky-proposal", "--resident-extrinsic-draws",
            "--resident-cupy-tile", "--resident-sky-refit", "--resident-time-quadrature",
        }
        unknown_osg = sorted(set(parsed) - allowed_osg_opts)
        if unknown_osg == ["--set"]:
            osg_sets = [v for opt, vals in _options(extra_tokens) if opt == "--set" for v in vals]
            if add_extrinsic and osg_sets and all(kv.strip().lower() in ("extrinsic_required=true", "extrinsic_required=1") for kv in osg_sets):
                unknown_osg = []
        if unknown_osg:
            raise SystemExit(
                "pseudo_pipe: --ledger-run --use-osg does not yet forward %s; pass supported resident options "
                "or initialize with rift-run ospool-submit directly" % ", ".join(unknown_osg))
        def _osg_val(opt):
            vals = parsed.get(opt)
            if not vals:
                raise SystemExit("pseudo_pipe: --ledger-run-args option %s requires a value" % opt)
            return vals[0]

        def _osg_int(opt):
            raw = _osg_val(opt)
            try:
                return int(raw)
            except ValueError:
                raise SystemExit("pseudo_pipe: --ledger-run-args option %s expects an integer, got %r" % (opt, raw))

        backend = _osg_val("--resident-backend") if "--resident-backend" in parsed else "cupy-noloop-2dsky"
        sky = _osg_val("--resident-sky-proposal") if "--resident-sky-proposal" in parsed else "network-2d"
        given = {}
        if "--resident-extrinsic-draws" in parsed:
            given["extrinsic_draws"] = _osg_int("--resident-extrinsic-draws")
        if "--resident-cupy-tile" in parsed:
            given["cupy_tile"] = _osg_int("--resident-cupy-tile")
        if "--resident-sky-refit" in parsed:
            given["sky_refit"] = _osg_val("--resident-sky-refit")
        if "--resident-time-quadrature" in parsed:
            given["time_quadrature"] = _osg_val("--resident-time-quadrature")
        if backend == "fake" and given:
            raise SystemExit("pseudo_pipe: %s apply to the GPU backends only" % ", ".join(sorted(given)))
        if backend != "fake":
            unapplied = unapplied_ile_options(ile_tokens)
            if unapplied:
                raise SystemExit(
                    "pseudo_pipe: --resident-backend %s does not apply ILE options %s"
                    % (backend, ", ".join(unapplied)))
        engine = dict(
            cwd=work_dir, mode="resident", backend=backend, sky_proposal=sky,
            protocol_version=1, ile_args=ile_tokens,
            resident_command=" ".join([
                shlex.quote(sys.executable), "-u", "-m", "RIFT.ledger.resident",
                "--run-dir", shlex.quote(ledger_dir), "--backend", shlex.quote(backend),
                "--sky-proposal", shlex.quote(sky), "--ipc-r", "{ipc_r}", "--ipc-w", "{ipc_w}",
            ]),
            command=" ".join([
                shlex.quote(sys.executable), "-u", "-m", "RIFT.ledger.resident", "--oneshot",
                "--run-dir", shlex.quote(ledger_dir), "--backend", shlex.quote(backend),
                "--sky-proposal", shlex.quote(sky), "--lease", "{lease}", "--keys", "{keys}",
                "--shard", "{shard}", "--log", "{log}", "--n", "{n}",
            ]),
        )
        if backend != "fake":
            engine.update(engine_settings(backend, given))
        os.makedirs(ledger_dir, exist_ok=True)
        cfg_path = os.path.join(ledger_dir, "config.json")
        eng_path = os.path.join(ledger_dir, "engine.json")
        if not os.path.exists(cfg_path):
            controller.write_atomic(eng_path, json.dumps(engine, indent=1, sort_keys=True))
            controller.init(ledger_dir, box, header, lnl_offset=lnl_offset,
                            extrinsic_required=bool(add_extrinsic))
        else:
            with open(cfg_path, "r") as f:
                stored_cfg = json.load(f)
            mismatches = []
            if stored_cfg.get("box") != box.to_json():
                mismatches.append("box")
            if bool(stored_cfg.get("extrinsic_required", False)) != bool(add_extrinsic):
                mismatches.append("extrinsic_required")
            if float(stored_cfg.get("lnl_offset", 0.0)) != float(lnl_offset):
                mismatches.append("lnl_offset")
            if stored_cfg.get("grid_header") != list(header):
                mismatches.append("grid_header")
            if not os.path.exists(eng_path):
                mismatches.append("engine.json")
            else:
                with open(eng_path, "r") as f:
                    stored_eng = json.load(f)
                check_keys = ("mode", "backend", "sky_proposal", "ile_args") + tuple(
                    k for k in engine if k not in ("cwd", "protocol_version", "resident_command", "command"))
                for key in dict.fromkeys(check_keys):
                    if stored_eng.get(key) != engine.get(key):
                        mismatches.append("engine." + key)
            if mismatches:
                raise SystemExit(
                    "pseudo_pipe: existing ledger directory %s is incompatible with the requested "
                    "configuration (%s); use a fresh run directory"
                    % (ledger_dir, ", ".join(mismatches)))
        image = singularity_image or os.environ.get("SINGULARITY_RIFT_IMAGE") or "vanilla"
        is_igwn = (pools == "IGWN")
        out = ospool.write_submit(
            ledger_dir, fleet=int(pilots), image=image,
            request_memory="%sM" % int(request_memory), request_disk=str(request_disk),
            gpus=bool(request_gpu), log_dir=log_dir,
            accounting_group=accounting_group, accounting_group_user=accounting_group_user,
            pools=pools, flock_local=flock_local, avoid_hosts=avoid_hosts,
            online_cbc_iir_gpu=(False if is_igwn else None),
            container_is_common=(False if is_igwn else None),
            defer_bundle_if_missing=True,
        )
        dag_lines = [
            "# BasicIteration --ledger-run --use-osg DAG (station + chirp-linked pilots)",
            "JOB ledger_station %s" % out["station"],
            "RETRY ledger_station 100",
            "ABORT-DAG-ON ledger_station 4 RETURN 4",
            "ABORT-DAG-ON ledger_station 5 RETURN 5",
            "JOB ledger_pilots %s" % out["submit"],
            "RETRY ledger_pilots %d" % int(retries),
        ]
        if out.get("bundle_pre"):
            dag_lines.append("SCRIPT PRE ledger_pilots %s" % out["bundle_pre"])
        dag_lines.append("")
        with open(dag_path, "w") as f:
            f.write("\n".join(dag_lines))
        return dict(out, dag=dag_path, ospool_dag=out["dag"], transport=transport)

    # Non-OSG BasicIteration: inproc (1 pilot) or spool (N pilots)
    arg_list = [
        "--transport", transport,
        *(["--fleet", str(int(pilots))] if transport == "spool" else []),
        "--run-dir", ledger_dir,
        "--ile-args-file", os.path.abspath(ile_args_file),
        "--prior-args-file", os.path.abspath(prior_args_file),
        *(["--grid-template", os.path.abspath(grid_template)] if grid_template else []),
        "--ile-exe", ile_exe,
    ] + extra_tokens
    sub_path = os.path.join(work_dir, "ledger_run.sub")
    sub_lines = [
        "universe = vanilla",
        "executable = %s" % exe,
        "arguments = \"%s\"" % " ".join(arg_list),
        "initialdir = %s" % work_dir,
        "request_memory = %d" % int(request_memory),
        "request_disk = %s" % str(request_disk),
        "output = %s/ledger.$(Cluster).$(Process).out" % log_dir,
        "error = %s/ledger.$(Cluster).$(Process).err" % log_dir,
        "log = %s/ledger.log" % log_dir,
        "getenv = True",
    ]
    if request_gpu:
        sub_lines.append("request_gpus = 1")
    if accounting_group:
        sub_lines.append("accounting_group = %s" % accounting_group)
    if accounting_group_user:
        sub_lines.append("accounting_group_user = %s" % accounting_group_user)
    sub_lines.append("queue %d" % int(pilots))
    with open(sub_path, "w") as f:
        f.write("\n".join(sub_lines) + "\n")
    with open(dag_path, "w") as f:
        f.write("\n".join([
            "# BasicIteration --ledger-run DAG (%s)" % transport,
            "JOB ledger_run %s" % sub_path,
            "RETRY ledger_run %d" % int(retries),
            "",
        ]))
    return dict(dag=dag_path, submit=sub_path, transport=transport)
