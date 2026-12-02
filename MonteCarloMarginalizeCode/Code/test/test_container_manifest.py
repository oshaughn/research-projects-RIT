"""
Tests for container family manifest parsing and the expression-valued
SingularityImage / selective-transfer / require_gpus wiring.

These run without a real HTCondor pool: the parser + expression builders are
pure, and the integration tests inspect the generated ``condor_cmds`` on the
job object returned by ``write_ILE_sub_simple``, plus the submit file the
backend renders in pure python.  Nothing here skips when HTCondor is absent;
``test_container_universe_effective_job_ad`` additionally hands that submit file
to ``condor_submit -dry-run`` wherever that executable exists.

Run directly:  python test/test_container_manifest.py
Or via pytest: pytest test/test_container_manifest.py
"""

import os
import shutil
import stat
import subprocess
import sys
import textwrap

import pytest

yaml = pytest.importorskip("yaml")  # manifest parsing requires PyYAML

import RIFT.misc.container_manifest as cm


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

MIXED_MANIFEST = textwrap.dedent(
    """
    version: 1
    fallback: ancient
    containers:
      - label: ancient
        image: /cvmfs/sw/rift_ancient_cuda11.sif
        cuda_capability_min: 3.0
        cuda_capability_max: 7.0
      - label: modern
        image: osdf:///igwn/rift_modern_cuda12.sif
        cuda_capability_min: 7.0
    """
)

ALL_CVMFS_MANIFEST = textwrap.dedent(
    """
    version: 1
    fallback: ancient
    containers:
      - label: ancient
        image: /cvmfs/sw/rift_ancient.sif
        cuda_capability_min: 3.0
      - label: modern
        image: /cvmfs/sw/rift_modern.sif
        cuda_capability_min: 7.0
    """
)


ALL_OSDF_MANIFEST = textwrap.dedent(
    """
    version: 1
    fallback: ancient
    containers:
      - label: ancient
        image: osdf:///igwn/sw/rift_ancient_cuda11.sif
        cuda_capability_min: 3.0
        cuda_capability_max: 7.0
      - label: modern
        image: osdf:///igwn/sw/rift_modern_cuda12.sif
        cuda_capability_min: 7.0
    """
)


def _write(tmp_path, text, name="fam.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


# ---------------------------------------------------------------------------
# 1. parser
# ---------------------------------------------------------------------------

def test_parser_sorts_and_resolves_fallback(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    # sorted by capability descending
    assert [c["label"] for c in m["containers"]] == ["modern", "ancient"]
    assert m["fallback"] == "ancient"
    assert m["capability_attr"] == cm.DEFAULT_CAPABILITY_ATTR


def test_parser_default_fallback_is_lowest(tmp_path):
    # no explicit fallback -> most-compatible (lowest-min) container
    text = MIXED_MANIFEST.replace("fallback: ancient\n", "")
    m = cm.load_container_manifest(_write(tmp_path, text))
    assert m["fallback"] == "ancient"


def test_parser_rejects_unknown_fallback(tmp_path):
    text = MIXED_MANIFEST.replace("fallback: ancient", "fallback: nope")
    with pytest.raises(cm.ContainerManifestError):
        cm.load_container_manifest(_write(tmp_path, text))


def test_parser_rejects_empty(tmp_path):
    with pytest.raises(cm.ContainerManifestError):
        cm.load_container_manifest(_write(tmp_path, "version: 1\ncontainers: []\n"))


def test_parser_rejects_missing_image(tmp_path):
    text = "containers:\n  - label: x\n    cuda_capability_min: 5.0\n"
    with pytest.raises(cm.ContainerManifestError):
        cm.load_container_manifest(_write(tmp_path, text))


# ---------------------------------------------------------------------------
# 2. expressions
# ---------------------------------------------------------------------------

def test_image_expression(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    expr = cm.build_singularity_image_expr(m)
    # Bare capability selector (NOT undefined-guarded): a GPU job must instead add
    # the build_capability_defined_requirement Requirements clause so it never
    # matches a slot where this would be undefined.
    assert expr == (
        'ifThenElse(TARGET.GPUs_Capability >= 7.0, '
        '"./rift_modern_cuda12.sif", "/cvmfs/sw/rift_ancient_cuda11.sif")'
    )
    # an expression must NOT be a quoted string literal
    assert not expr.startswith('"')


def test_transfer_expression_is_comma_free_ternary(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    expr = cm.build_transfer_input_expr(m)
    assert expr == (
        '$$([ (TARGET.GPUs_Capability >= 7.0 ? '
        '"osdf:///igwn/rift_modern_cuda12.sif" : "") ])'
    )
    # the token sits inside a comma-separated transfer_input_files list, so it
    # must contain no commas of its own
    assert "," not in expr


def test_transfer_expression_none_when_all_in_place(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, ALL_CVMFS_MANIFEST))
    assert cm.build_transfer_input_expr(m) is None


def test_require_gpus_floor(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    assert cm.build_require_gpus_floor(m) == "Capability >= 3.0"


def test_selectors_are_not_undefined_guarded(tmp_path):
    # The capability selectors must NOT default an undefined-capability slot to the
    # fallback image: that slot could be a Blackwell that hard-fails on the older
    # fallback.  The safe fix is the Requirements exclusion below, not a guess.
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    assert "=?= undefined" not in cm.build_singularity_image_expr(m)
    assert "=?= undefined" not in cm.build_transfer_input_expr(m)
    assert "=?= undefined" not in cm.build_container_image_select(
        cm.load_container_manifest(_write(tmp_path, ALL_OSDF_MANIFEST, "osdf.yaml")))


def test_capability_defined_requirement(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    # excludes slots that don't advertise the (machine-level) capability attr
    assert cm.build_capability_defined_requirement(m) == "TARGET.GPUs_Capability =!= undefined"


def test_capability_defined_requirement_respects_attr_override(tmp_path, monkeypatch):
    monkeypatch.setenv("RIFT_GPU_CAPABILITY_ATTR", "CUDACapability")
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    assert cm.build_capability_defined_requirement(m) == "TARGET.CUDACapability =!= undefined"


def test_fallback_single_image(tmp_path):
    # MIXED fallback (ancient) is a CVMFS image -> referenced in place, no transfer
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    runtime, transfer = cm.build_fallback_single_image(m)
    assert runtime == "/cvmfs/sw/rift_ancient_cuda11.sif"
    assert transfer is None
    # an osdf fallback -> runtime is ./basename and it IS transferred
    osdf_text = MIXED_MANIFEST.replace("/cvmfs/sw/rift_ancient_cuda11.sif",
                                       "osdf:///igwn/rift_ancient_cuda11.sif")
    m2 = cm.load_container_manifest(_write(tmp_path, osdf_text, name="fam2.yaml"))
    runtime2, transfer2 = cm.build_fallback_single_image(m2)
    assert runtime2 == "./rift_ancient_cuda11.sif"
    assert transfer2 == "osdf:///igwn/rift_ancient_cuda11.sif"


def test_capability_attr_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("RIFT_GPU_CAPABILITY_ATTR", "CUDACapability")
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    assert "TARGET.CUDACapability >=" in cm.build_singularity_image_expr(m)


# ---------------------------------------------------------------------------
# 3-5. integration with write_ILE_sub_simple (inspect generated condor_cmds)
# ---------------------------------------------------------------------------

def _make_ile_job(tmp_path, monkeypatch, singularity_image):
    """Call write_ILE_sub_simple in an isolated cwd; return its condor_cmds dict.

    Skips if the dag_utils_generic backend cannot be imported in this env.
    """
    dag = pytest.importorskip("RIFT.misc.dag_utils_generic")
    monkeypatch.chdir(tmp_path)
    job, _ = dag.write_ILE_sub_simple(
        tag="ILE",
        log_dir=str(tmp_path) + "/",
        exe="/usr/bin/true",
        arg_str="--foo bar",
        transfer_files=["../all.net"],
        use_singularity=True,
        singularity_image=singularity_image,
        request_gpu=True,
        cache_file="local.cache",
    )
    return dict(job.condor_cmds)


def test_integration_family_mixed(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "RIFT_REQUIRE_GPUS", '(DeviceName=!="Tesla K10.G1.8GB")'
    )
    cmds = _make_ile_job(tmp_path, monkeypatch, _write(tmp_path, MIXED_MANIFEST))

    img = cmds["MY.SingularityImage"]
    assert img.startswith("ifThenElse(")          # expression, not a literal
    assert not img.startswith('"')

    # selective transfer: exactly one $$() token, whole family NOT dumped
    tif = cmds["transfer_input_files"]
    assert tif.count("$$([") == 1
    assert "/cvmfs/sw/rift_ancient_cuda11.sif" not in tif  # cvmfs image not transferred
    assert tif.count("osdf:///igwn/rift_modern_cuda12.sif") == 1

    # floor composed with (not replacing) the user's RIFT_REQUIRE_GPUS
    rg = cmds["require_gpus"]
    assert "Capability >= 3.0" in rg
    assert 'DeviceName=!="Tesla K10.G1.8GB"' in rg
    assert "&&" in rg

    # GPU family job: Requirements exclude slots that don't advertise the
    # machine-level capability attr (else the selection $$/ifThenElse holds).
    assert "TARGET.GPUs_Capability =!= undefined" in cmds["requirements"]


def test_integration_all_cvmfs_no_transfer_token(tmp_path, monkeypatch):
    cmds = _make_ile_job(tmp_path, monkeypatch, _write(tmp_path, ALL_CVMFS_MANIFEST))
    assert "$$([" not in cmds.get("transfer_input_files", "")
    # still an expression-valued image + a capability floor
    assert cmds["MY.SingularityImage"].startswith("ifThenElse(")
    assert "Capability >= 3.0" in cmds["require_gpus"]


def test_backward_compat_single_sif(tmp_path, monkeypatch):
    monkeypatch.delenv("RIFT_REQUIRE_GPUS", raising=False)
    cmds = _make_ile_job(tmp_path, monkeypatch, "./foo.sif")
    # byte-identical legacy behavior: quoted literal, no $$() token, no floor
    assert cmds["MY.SingularityImage"] == '"./foo.sif"'
    assert "$$([" not in cmds.get("transfer_input_files", "")
    assert "require_gpus" not in cmds


# ---------------------------------------------------------------------------
# 6. container universe: $$()-substituted container_image selection (OSG-safe)
# ---------------------------------------------------------------------------

def test_container_image_select_expression(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, ALL_OSDF_MANIFEST))
    expr = cm.build_container_image_select(m)
    # A $$() match-time substitution token over BASENAMES.  condor_submit derives the
    # job ad's ContainerImage as the text after the LAST '/', *before* any $$
    # expansion, so a selector containing a path is truncated and the job holds at the
    # execute point ("Unable to download or build singularity image ...sif\") ])",
    # observed live on an OSPool glidein).  With no '/' the token survives intact and
    # the schedd expands it at match time.
    assert expr.startswith("$$([ ") and expr.endswith(" ])")
    assert "/" not in expr                                        # THE invariant
    assert "=?= undefined" not in expr                            # not a guess-guard
    assert "ifThenElse(TARGET.GPUs_Capability >= 7.0," in expr
    assert '"rift_modern_cuda12.sif"' in expr                     # basename branch
    assert '"rift_ancient_cuda11.sif"' in expr                    # fallback basename


def test_container_image_select_rejects_in_place_images(tmp_path):
    # An in-place (CVMFS/local) image can only be named by its full path, which would
    # reintroduce the '/' truncation.  Refuse loudly rather than emit a submit file
    # that holds every job.
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    with pytest.raises(cm.ContainerManifestError) as exc:
        cm.build_container_image_select(m)
    assert "ancient" in str(exc.value)
    # ... but the CPU-only single-image path is unaffected: it is a plain literal that
    # condor_submit handles correctly.
    assert cm.build_container_image_select(m, request_gpu=False) == "/cvmfs/sw/rift_ancient_cuda11.sif"


def test_integration_container_universe(tmp_path, monkeypatch):
    # Opt-in container-universe mode: per-machine image via $$()-substituted
    # container_image; no MY.SingularityImage / BindCVMFS / $$() transfer token;
    # universe=container; require_gpus floor still applied.
    monkeypatch.setenv("RIFT_CONTAINER_UNIVERSE", "1")
    monkeypatch.delenv("RIFT_REQUIRE_GPUS", raising=False)
    monkeypatch.chdir(tmp_path)
    dag = pytest.importorskip("RIFT.misc.dag_utils_generic")
    job, _ = dag.write_ILE_sub_simple(
        tag="ILE",
        log_dir=str(tmp_path) + "/",
        exe="/usr/bin/true",
        arg_str="--foo bar",
        transfer_files=["../all.net"],
        use_singularity=True,
        singularity_image=_write(tmp_path, ALL_OSDF_MANIFEST),
        request_gpu=True,
        cache_file="local.cache",
    )
    cmds = dict(job.condor_cmds)

    ci = cmds["container_image"]
    assert ci.startswith("$$([")               # match-time substitution, unquoted
    assert not ci.startswith('"')
    assert "/" not in ci                       # else condor_submit truncates it
    assert "MY.SingularityImage" not in cmds    # the OSG-breaking attr is gone
    assert "MY.SingularityBindCVMFS" not in cmds

    # container_image names only a basename, so the image must arrive by transfer:
    # exactly one comma-free $$() token carrying the full URLs.
    tif = cmds["transfer_input_files"]
    assert tif.count("$$([") == 1
    assert "osdf:///igwn/sw/rift_modern_cuda12.sif" in tif
    # ... and TransferInput is pinned, so condor_submit does not append the basename
    # selector to it as a bogus extra input file.
    assert cmds["MY.TransferInput"] == '"' + tif.replace('"', '\\"') + '"'

    assert "Capability >= 3.0" in cmds["require_gpus"]         # floor still steers GPUs
    # GPU family job: still excludes slots that don't advertise the capability attr
    assert "TARGET.GPUs_Capability =!= undefined" in cmds["requirements"]

    assert job.universe == "container"          # HTCondor container universe


def test_container_image_select_no_gpu_collapses_to_single(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    # A job that requests no GPU has no capability to key on -- a $$() expression
    # would not resolve on a CPU-only slot and would HOLD the job.  Collapse to
    # the single (CPU-safe) fallback image: a plain literal, no $$(), no ifThenElse.
    val = cm.build_container_image_select(m, request_gpu=False)
    assert val == "/cvmfs/sw/rift_ancient_cuda11.sif"   # the fallback image, verbatim
    assert "$$(" not in val
    assert "ifThenElse" not in val


def test_integration_cip_container_universe_single_image(tmp_path, monkeypatch):
    # CIP is CPU-only: under container universe it must use a SINGLE fixed
    # container (the fallback image), never the $$() capability selection.
    monkeypatch.setenv("RIFT_CONTAINER_UNIVERSE", "1")
    monkeypatch.chdir(tmp_path)
    dag = pytest.importorskip("RIFT.misc.dag_utils_generic")
    job, _ = dag.write_CIP_sub(
        tag="CIP",
        out_dir=str(tmp_path),
        log_dir=str(tmp_path) + "/",
        exe="/usr/bin/true",
        arg_str="--foo bar",
        transfer_files=["../all.net"],
        use_singularity=True,
        singularity_image=_write(tmp_path, MIXED_MANIFEST),
    )
    cmds = dict(job.condor_cmds)
    ci = cmds["container_image"]
    assert ci == "/cvmfs/sw/rift_ancient_cuda11.sif"   # single fixed fallback image
    assert "$$(" not in ci                              # NOT a capability $$() selection
    assert "MY.SingularityImage" not in cmds
    assert "$$([" not in cmds.get("transfer_input_files", "")
    assert "require_gpus" not in cmds                   # CPU job: no GPU floor
    assert job.universe == "container"


def test_integration_cip_legacy_single_image(tmp_path, monkeypatch):
    # CIP (CPU-only) on the LEGACY path: a single QUOTED fallback MY.SingularityImage
    # (a bare path is a ClassAd parse error), NOT the family $$()/ifThenElse selection
    # (a CPU slot can't resolve it), no $$() transfer token, and NO capability
    # Requirements exclusion (CIP requests no GPU, so it must not be GPU-constrained).
    monkeypatch.delenv("RIFT_CONTAINER_UNIVERSE", raising=False)
    monkeypatch.chdir(tmp_path)
    dag = pytest.importorskip("RIFT.misc.dag_utils_generic")
    job, _ = dag.write_CIP_sub(
        tag="CIP",
        out_dir=str(tmp_path),
        log_dir=str(tmp_path) + "/",
        exe="/usr/bin/true",
        arg_str="--foo bar",
        transfer_files=["../all.net"],
        use_singularity=True,
        singularity_image=_write(tmp_path, MIXED_MANIFEST),
    )
    cmds = dict(job.condor_cmds)
    assert cmds["MY.SingularityImage"] == '"/cvmfs/sw/rift_ancient_cuda11.sif"'  # single, quoted
    assert "ifThenElse" not in cmds["MY.SingularityImage"]
    assert "container_image" not in cmds
    assert "$$([" not in cmds.get("transfer_input_files", "")
    assert "=!= undefined" not in cmds.get("requirements", "")   # CPU job: no GPU exclusion
    assert "require_gpus" not in cmds


@pytest.mark.parametrize("role", ["ILE", "ILE_STRING", "CALPILOT"])
@pytest.mark.parametrize("request_gpu", [True, False])
def test_container_universe_effective_job_ad(tmp_path, monkeypatch, role, request_gpu):
    """Check the SUBMITTED text, not just the job object: object-level checks
    miss selector truncation.

    Two legs, neither of which skips.  The submit-file leg runs EVERYWHERE: the
    HTCondor backend has a pure-python submit-file renderer, so the selector can
    always be read back as written, and a value that acquires a newline (which
    silently truncates the selector into a different, still-plausible submit
    description) fails here with no HTCondor present.  The condor_submit leg --
    the only one that also proves condor's own parser resolves the expression --
    additionally runs wherever condor_submit is on PATH, i.e. a submit host or a
    Condor-enabled gate.

    Deliberately NOT a pytest.skip when condor_submit is absent.  This file is a
    member of .travis/test-core-units.sh, whose runner has no HTCondor, so six
    parametrized skips would spend that gate's skip budget on cases that can
    never run there -- and the gate's outcome accounting, which exists to stop a
    skip absorbing a lost check, would fail on a check that is not lost.
    """
    import json

    from RIFT.misc import dag_utils_generic as dag

    monkeypatch.setenv("RIFT_CONTAINER_UNIVERSE", "1")
    monkeypatch.chdir(tmp_path)
    manifest = _write(tmp_path, ALL_OSDF_MANIFEST)
    (tmp_path / "all.net").write_text("fixture\n")
    (tmp_path / "args_ile.txt").write_text("--n-max 1\n")
    (tmp_path / "consolidated_0.composite").write_text("fixture\n")
    common = dict(tag=role, exe="/usr/bin/true", log_dir=str(tmp_path) + "/",
                  use_singularity=True, singularity_image=manifest,
                  request_gpu=request_gpu, transfer_files=[str(tmp_path / "all.net")])
    if role.startswith("ILE"):
        if role == "ILE_STRING":
            common["transfer_files"] = str(tmp_path / "all.net")
        job, sub = dag.write_ILE_sub_simple(cache_file="local.cache", arg_str="--gpu --force-xpy --vectorized", **common)
    else:
        job, sub = dag.write_calpilot_sub(working_directory=str(tmp_path),
                                         ile_args_file=str(tmp_path / "args_ile.txt"), **common)
    cmds = dict(job.condor_cmds)
    if request_gpu:
        assert "/" not in cmds["container_image"]
        assert str(tmp_path / "all.net") + "," in cmds["transfer_input_files"]
        assert "osdf:///" in cmds["transfer_input_files"]
        assert "MY.TransferInput" in cmds
    else:
        assert cmds["container_image"] == "osdf:///igwn/sw/rift_ancient_cuda11.sif"
        assert "$$(" not in cmds["transfer_input_files"]
        assert "MY.TransferInput" not in cmds
    job.add_condor_cmd("macroevent", "0")
    job.add_condor_cmd("macroiteration", "0")
    job.add_condor_cmd("macroiterationprev", "0")
    job.write_sub_file()

    # Leg 1, everywhere: the values as WRITTEN.  Keys are matched case-folded
    # because the renderer used depends on whether the htcondor bindings are
    # importable, and only the VALUES are the contract here.
    written = {}
    with open(str(sub)) as fh:
        sub_text = fh.read()
    for line in sub_text.splitlines():
        key, sep, value = line.partition("=")
        if not sep:
            continue                       # 'queue N', and any truncated remnant
        key = key.strip().lower()
        if key.startswith("+"):
            key = "my." + key[1:]          # the two spellings of a custom attribute
        written.setdefault(key, value.strip())
    assert written["container_image"] == cmds["container_image"]
    if request_gpu:
        # A selector truncated on write reaches this comparison short, not wrong.
        assert written["transfer_input_files"] == cmds["transfer_input_files"]
        assert written["my.transferinput"] == cmds["MY.TransferInput"]
    else:
        assert "$$(" not in written["transfer_input_files"]
        assert "my.transferinput" not in written

    # Leg 2, Condor-enabled environments only: condor's own parser resolves the
    # expression and reports what the job would actually run with.
    submit = shutil.which("condor_submit")
    if submit:
        ad_path = tmp_path / "effective.ad"
        result = subprocess.run([submit, "-disable", "-dry-run", str(ad_path), str(sub)],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        ad = {}
        for line in ad_path.read_text().splitlines():
            key, sep, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if sep and key in ("ContainerImage", "TransferInput"):
                ad[key] = json.loads(value)
        if request_gpu:
            assert ad["ContainerImage"] == cmds["container_image"]
            assert ad["TransferInput"] == cmds["transfer_input_files"].replace("$(macroiteration)", "0")
            assert "ifThenElse" not in ad["TransferInput"]  # no spurious basename input
        else:
            assert ad["ContainerImage"] == "rift_ancient_cuda11.sif"
            assert "$$(" not in ad["TransferInput"]


def _make_calibration_job(tmp_path, monkeypatch, manifest, container_universe):
    if container_universe:
        monkeypatch.setenv("RIFT_CONTAINER_UNIVERSE", "1")
    else:
        monkeypatch.delenv("RIFT_CONTAINER_UNIVERSE", raising=False)
    monkeypatch.chdir(tmp_path)
    dag = pytest.importorskip("RIFT.misc.dag_utils_generic")
    job, _ = dag.write_calibration_uncertainty_reweighting_sub(
        tag="Calib_reweight",
        log_dir=str(tmp_path) + "/",
        exe="/usr/bin/true",
        pickle_file=str(tmp_path / "event.pickle"),
        posterior_file=str(tmp_path / "posterior.dat"),
        transfer_files=[],
        use_osg=True,
        use_singularity=True,
        singularity_image=manifest,
    )
    return job, dict(job.condor_cmds)


def test_calibration_family_legacy_uses_fallback_not_manifest(tmp_path, monkeypatch):
    manifest = _write(tmp_path, ALL_OSDF_MANIFEST)
    job, cmds = _make_calibration_job(tmp_path, monkeypatch, manifest, False)
    assert job.universe == "vanilla"
    assert cmds["MY.SingularityImage"] == '"./rift_ancient_cuda11.sif"'
    assert manifest not in cmds["MY.SingularityImage"]
    assert "ifThenElse" not in cmds["MY.SingularityImage"]
    assert cmds["transfer_input_files"].count(
        "osdf:///igwn/sw/rift_ancient_cuda11.sif"
    ) == 1
    assert "osdf:///igwn/sw/rift_modern_cuda12.sif" not in cmds["transfer_input_files"]


def test_calibration_family_container_universe_uses_fallback_not_manifest(
    tmp_path, monkeypatch
):
    manifest = _write(tmp_path, ALL_OSDF_MANIFEST)
    job, cmds = _make_calibration_job(tmp_path, monkeypatch, manifest, True)
    assert job.universe == "container"
    assert cmds["container_image"] == "osdf:///igwn/sw/rift_ancient_cuda11.sif"
    assert manifest not in cmds["container_image"]
    assert "MY.SingularityImage" not in cmds
    assert "MY.SingularityBindCVMFS" not in cmds
    assert "$$(" not in cmds["container_image"]
    assert "rift_modern_cuda12.sif" not in cmds["transfer_input_files"]

    # Exercise the same emission path used by a build-only pseudo-pipe run.
    job.write_sub_file()
    submit = (tmp_path / "Calib_reweight.sub").read_text()
    assert "universe = container" in submit
    assert "container_image = osdf:///igwn/sw/rift_ancient_cuda11.sif" in submit
    assert "fam.yaml" not in submit


# ---------------------------------------------------------------------------
# 7. runtime-selection wrapper fallback
# ---------------------------------------------------------------------------

def test_runtime_wrapper_text_contents(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, MIXED_MANIFEST))
    text = cm.build_runtime_selection_wrapper(m, inner_command="./ile_pre.sh")
    assert text.startswith("#!/bin/bash")
    assert '"./rift_modern_cuda12.sif"' in text
    assert '"/cvmfs/sw/rift_ancient_cuda11.sif"' in text
    assert '"osdf:///igwn/rift_modern_cuda12.sif"' in text
    assert 'FALLBACK_LABEL="ancient"' in text
    assert 'INNER_COMMAND="./ile_pre.sh"' in text
    bash = shutil.which("bash")
    if bash:
        r = subprocess.run([bash, "-n", "-c", text], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("awk"),
                    reason="needs bash + awk to exercise the wrapper")
def test_runtime_wrapper_selects_by_capability(tmp_path):
    anc = tmp_path / "anc.sif"; anc.write_text("x")
    mod = tmp_path / "mod.sif"; mod.write_text("x")
    manifest_text = textwrap.dedent(
        """
        version: 1
        fallback: ancient
        containers:
          - label: ancient
            image: {anc}
            cuda_capability_min: 3.0
            cuda_capability_max: 7.0
          - label: modern
            image: {mod}
            cuda_capability_min: 7.0
        """
    ).format(anc=anc, mod=mod)
    m = cm.load_container_manifest(_write(tmp_path, manifest_text))
    wrapper = tmp_path / "select.sh"
    wrapper.write_text(cm.build_runtime_selection_wrapper(m, inner_command="/bin/true"))
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)

    fakebin = tmp_path / "bin"; fakebin.mkdir()
    fake = fakebin / "apptainer"
    fake.write_text('#!/bin/bash\necho "APPTAINER $*"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, PATH="{}:{}".format(fakebin, os.environ["PATH"]))

    def run(cap):
        env2 = dict(env, RIFT_CONTAINER_FORCE_CAP=cap)
        return subprocess.run([str(wrapper)], capture_output=True, text=True, env=env2)

    r = run("12.0")
    assert r.returncode == 0, r.stderr
    assert "selected: modern" in r.stderr
    r = run("5.0")
    assert "selected: ancient" in r.stderr
    r = run("2.0")
    assert "fallback" in r.stderr and "selected: ancient" in r.stderr


def test_integration_runtime_select(tmp_path, monkeypatch):
    monkeypatch.delenv("RIFT_CONTAINER_UNIVERSE", raising=False)
    monkeypatch.setenv("RIFT_CONTAINER_RUNTIME_SELECT", "1")
    monkeypatch.delenv("RIFT_REQUIRE_GPUS", raising=False)
    monkeypatch.setenv("SINGULARITY_BASE_EXE_DIR", "/opt/rift/bin/")
    cmds = _make_ile_job(tmp_path, monkeypatch, _write(tmp_path, MIXED_MANIFEST))

    assert "MY.SingularityImage" not in cmds
    assert "MY.SingularityBindCVMFS" not in cmds
    assert "transfer_executable" not in cmds
    assert "$$([" not in cmds.get("transfer_input_files", "")
    assert "Capability >= 3.0" in cmds["require_gpus"]

    wrapper = tmp_path / "rift_container_select.sh"
    assert wrapper.exists()
    body = wrapper.read_text()
    assert body.startswith("#!/bin/bash")
    assert 'INNER_COMMAND="/opt/rift/bin/true"' in body


if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__), "-v"]))


# ---------------------------------------------------------------------------
# per-host ILE profiles: executable + memory selected from the same branch
# ---------------------------------------------------------------------------

PROFILE_MANIFEST = textwrap.dedent(
    """
    version: 1
    fallback: ancient
    containers:
      - label: ancient
        image: osdf:///igwn/sw/rift_ancient_cuda11.sif
        cuda_capability_min: 3.0
        cuda_capability_max: 7.0
      - label: modern
        image: osdf:///igwn/sw/rift_modern_cuda12.sif
        cuda_capability_min: 7.0
      - label: jax_big
        image: osdf:///igwn/sw/rift_modern_cuda12.sif
        cuda_capability_min: 7.0
        select_requirements: TARGET.GPUs_GlobalMemoryMb >= 40000
        ile_exe: integrate_likelihood_extrinsic_jax
        request_memory: 16000
    """
)

BIG_COND = "TARGET.GPUs_Capability >= 7.0 && ((TARGET.GPUs_GlobalMemoryMb >= 40000) =?= true)"
EXE_ARG = "--rift-ile-exe=$$([MY.RIFTILEExe])"


def _conditions(expr):
    import re
    return re.findall(r"ifThenElse\((.*?), ", expr)


def test_profile_parser_and_selector_order(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, PROFILE_MANIFEST))
    assert cm.has_ile_profiles(m)
    assert not cm.has_ile_profiles(cm.load_container_manifest(_write(tmp_path, ALL_OSDF_MANIFEST, "b.yaml")))
    label = cm.build_profile_label_expr(m)
    # at equal capability minimum the entry with select_requirements is tested first;
    # =?= true makes an unadvertised attribute fall through instead of going undefined
    assert label == ('ifThenElse(' + BIG_COND + ', "jax_big", '
                     'ifThenElse(TARGET.GPUs_Capability >= 7.0, "modern", "ancient"))')
    mem = cm.build_request_memory_expr(m, 4096)
    assert mem == ('ifThenElse(' + BIG_COND + ', 16000, '
                   'ifThenElse(TARGET.GPUs_Capability >= 7.0, 4096, 4096))')
    exe = cm.build_ile_exe_expr(m, "/usr/bin/integrate_likelihood_extrinsic_batchmode", "/usr/bin/")
    assert exe == ('ifThenElse(' + BIG_COND + ', "/usr/bin/integrate_likelihood_extrinsic_jax", '
                   'ifThenElse(TARGET.GPUs_Capability >= 7.0, "/usr/bin/integrate_likelihood_extrinsic_batchmode", '
                   '"/usr/bin/integrate_likelihood_extrinsic_batchmode"))')
    # every choice the job makes walks the SAME branches, so image, executable and
    # memory always come from one manifest entry
    cond = _conditions(label)
    assert len(cond) == 2
    for expr in (mem, exe, cm.build_singularity_image_expr(m), cm.build_container_image_select(m)):
        assert _conditions(expr) == cond


def test_profile_memory_constant_when_uniform(tmp_path):
    m = cm.load_container_manifest(_write(tmp_path, ALL_OSDF_MANIFEST))
    assert cm.build_request_memory_expr(m, 4096) == "4096"


@pytest.mark.parametrize("old, new, message", [
    ("request_memory: 16000", "request_memory: lots", "request_memory"),
    ("request_memory: 16000", "request_memory: 0", "request_memory"),
    ("request_memory: 16000", "request_memory: true", "request_memory"),
    ("select_requirements: TARGET.GPUs_GlobalMemoryMb >= 40000", "select_requirements: max({1,2}) > 1", "select_requirements"),
    ("select_requirements: TARGET.GPUs_GlobalMemoryMb >= 40000", "select_requirements: TARGET.Memory/2 > 1", "select_requirements"),
    ("select_requirements: TARGET.GPUs_GlobalMemoryMb >= 40000", "select_requirements: 5", "select_requirements"),
    ("ile_exe: integrate_likelihood_extrinsic_jax", 'ile_exe: "a b"', "ile_exe"),
    ("ile_exe: integrate_likelihood_extrinsic_jax", "ile_exe: \"it's\"", "ile_exe"),
    ("ile_exe: integrate_likelihood_extrinsic_jax", "ile_exe: \"$HOME/x\"", "ile_exe"),
])
def test_profile_parser_rejects(tmp_path, old, new, message):
    text = PROFILE_MANIFEST.replace(old, new)
    assert text != PROFILE_MANIFEST
    with pytest.raises(cm.ContainerManifestError) as exc:
        cm.load_container_manifest(_write(tmp_path, text))
    assert message in str(exc.value)


def test_profile_parser_rejects_conditional_fallback(tmp_path):
    text = PROFILE_MANIFEST.replace("fallback: ancient", "fallback: jax_big")
    with pytest.raises(cm.ContainerManifestError):
        cm.load_container_manifest(_write(tmp_path, text))


def test_profile_select_requirements_needs_capability_min(tmp_path):
    # without a minimum the entry would sort below every capability test and never win
    text = PROFILE_MANIFEST.replace("    cuda_capability_min: 7.0\n    select_requirements",
                                    "    select_requirements")
    assert text != PROFILE_MANIFEST
    with pytest.raises(cm.ContainerManifestError) as exc:
        cm.load_container_manifest(_write(tmp_path, text))
    assert "cuda_capability_min" in str(exc.value)


def test_runtime_wrapper_refuses_select_requirements(tmp_path):
    # the wrapper only sees the GPU capability, so it would pick another entry
    m = cm.load_container_manifest(_write(tmp_path, PROFILE_MANIFEST))
    with pytest.raises(cm.ContainerManifestError):
        cm.build_runtime_selection_wrapper(m)


def _profile_job(tmp_path, monkeypatch, container_universe=False, **kw):
    if container_universe:
        monkeypatch.setenv("RIFT_CONTAINER_UNIVERSE", "1")
    else:
        monkeypatch.delenv("RIFT_CONTAINER_UNIVERSE", raising=False)
    monkeypatch.delenv("RIFT_CONTAINER_RUNTIME_SELECT", raising=False)
    monkeypatch.delenv("SINGULARITY_BASE_EXE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    from RIFT.misc import dag_utils_generic as dag
    args = dict(tag="ILE", log_dir=str(tmp_path) + "/", exe="/somewhere/integrate_likelihood_extrinsic_batchmode",
                arg_str="--foo bar", transfer_files=["../all.net"], use_singularity=True,
                singularity_image=_write(tmp_path, PROFILE_MANIFEST), request_gpu=True,
                cache_file="local.cache", request_memory=4096, ile_profiles=True)
    args.update(kw)
    job, sub = dag.write_ILE_sub_simple(**args)
    return job, sub, dict(job.condor_cmds)


def _written_sub(job, sub):
    """The submit file as written: every key once (a duplicate would hide an override)."""
    job.add_condor_cmd("macroevent", "0")
    job.write_sub_file()
    lines = [l for l in open(str(sub)).read().splitlines() if "=" in l]
    keys = [l.partition("=")[0].strip().lower() for l in lines]
    assert len(keys) == len(set(keys)), keys
    return {k: l.partition("=")[2].strip() for k, l in zip(keys, lines)}


def test_integration_profiles_select_exe_and_memory(tmp_path, monkeypatch):
    job, sub, cmds = _profile_job(tmp_path, monkeypatch)
    m = cm.load_container_manifest(str(tmp_path / "fam.yaml"))
    assert cmds["request_memory"] == cm.build_request_memory_expr(m, 4096)
    assert cmds["MY.RIFTILEExe"] == cm.build_ile_exe_expr(
        m, "/usr/bin/integrate_likelihood_extrinsic_batchmode", "/usr/bin/")
    assert cmds["MY.RIFTILEProfileMatched"] == '"$$([MY.RIFTILEProfile])"'
    assert job.arguments == [EXE_ARG]
    assert "environment" not in cmds
    # no frame prescript here, so ILE runs through the dispatcher, on one GPU
    assert job.executable == "ile_dispatch.sh"
    assert "../ile_dispatch.sh" in cmds["transfer_input_files"]
    text = (tmp_path / "ile_dispatch.sh").read_text()
    assert '"${RIFT_ILE_EXE_SEL:-/usr/bin/integrate_likelihood_extrinsic_batchmode}"' in text
    assert 'RIFT_ILE_GPU_FANOUT="${RIFT_ILE_GPU_FANOUT:-1}"' in text
    assert "TARGET.GPUs_Capability =!= undefined" in cmds["requirements"]
    written = _written_sub(job, sub)
    assert written["arguments"].rstrip('"').endswith(EXE_ARG)


def test_integration_profiles_default_off(tmp_path, monkeypatch):
    # opt-in: builders other than BasicIteration's ILE/puff/fetch never swap
    job, _, cmds = _profile_job(tmp_path, monkeypatch, ile_profiles=False, request_memory=8192)
    job2, _, _ = _profile_job(tmp_path, monkeypatch, ile_profiles=None)
    from RIFT.misc import dag_utils_generic as dag
    import inspect
    assert inspect.signature(dag.write_ILE_sub_simple).parameters["ile_profiles"].default is False
    assert cmds["request_memory"] == "8192M"
    assert "MY.RIFTILEExe" not in cmds
    assert job.arguments == [] and job2.arguments == []
    assert job.executable.endswith("integrate_likelihood_extrinsic_batchmode")


def test_integration_profiles_cpu_job_ignored(tmp_path, monkeypatch):
    job, _, cmds = _profile_job(tmp_path, monkeypatch, request_gpu=False)
    assert cmds["request_memory"] == "4096M"
    assert "MY.RIFTILEExe" not in cmds
    assert job.arguments == []


def test_integration_profiles_survive_later_environment(tmp_path, monkeypatch):
    # condor_commands / the hyperpipeline helper may set environment afterwards
    job, sub, cmds = _profile_job(tmp_path, monkeypatch, condor_commands={"environment": '"FOO=1"'})
    job.add_condor_cmd("environment", '"RIFT_HYPERPIPELINE_FORMAT=1"')
    assert job.arguments == [EXE_ARG]
    assert _written_sub(job, sub)["arguments"].rstrip('"').endswith(EXE_ARG)


def test_integration_profiles_leave_resolved_env_alone(tmp_path, monkeypatch):
    # OSG + RIFT_GETENV_RESOLVE: values with spaces/quotes must not be rewritten
    from RIFT.misc import dag_utils_generic as dag
    monkeypatch.setattr(dag, "default_resolved_env", " RIFT_X=1 ")
    monkeypatch.setenv("RIFT_X", "a b")
    monkeypatch.setenv("RIFT_REQUIRE_GPUS", 'DeviceName =!= "Tesla K10.G1.8GB"')
    _, _, on = _profile_job(tmp_path, monkeypatch, use_osg=True)
    _, _, off = _profile_job(tmp_path, monkeypatch, use_osg=True, ile_profiles=False)
    assert on["environment"] == off["environment"]


def test_integration_profiles_refuse_runtime_select(tmp_path, monkeypatch):
    monkeypatch.setenv("RIFT_CONTAINER_RUNTIME_SELECT", "1")
    monkeypatch.chdir(tmp_path)
    from RIFT.misc import dag_utils_generic as dag
    with pytest.raises(cm.ContainerManifestError):
        dag.write_ILE_sub_simple(tag="ILE", log_dir=str(tmp_path) + "/", exe="/usr/bin/true",
                                 arg_str="--foo bar", transfer_files=["../all.net"], use_singularity=True,
                                 singularity_image=_write(tmp_path, PROFILE_MANIFEST), request_gpu=True,
                                 cache_file="local.cache", ile_profiles=True)


def test_integration_profiles_refuse_non_condor_backend(tmp_path, monkeypatch):
    from RIFT.misc import dag_utils_generic as dag
    monkeypatch.setattr(dag, "current_backend_name", lambda: "slurm")
    with pytest.raises(cm.ContainerManifestError):
        _profile_job(tmp_path, monkeypatch)


def test_integration_profiles_shared_prescript_order(tmp_path, monkeypatch):
    # ILE and ILE_extr both write ../ile_pre.sh; the LAST writer wins.  The hook must
    # survive ILE_extr (no profiles) being written after ILE.
    common = dict(frames_dir=str(tmp_path / "frames"), cache_file=None)
    _profile_job(tmp_path, monkeypatch, **common)
    job, _, _ = _profile_job(tmp_path, monkeypatch, tag="ILE_extr", ile_profiles=False, **common)
    text = (tmp_path / "ile_pre.sh").read_text()
    assert '"${RIFT_ILE_EXE_SEL:-/usr/bin/integrate_likelihood_extrinsic_batchmode}"' in text
    assert job.arguments == []


@pytest.mark.parametrize("with_arg", [True, False])
def test_launcher_takes_exe_from_argument(tmp_path, with_arg):
    """Run the generated launcher: the argument picks the executable and is removed."""
    from RIFT.misc import dag_utils_generic as dag
    for name in ("default", "chosen"):
        script = tmp_path / name
        script.write_text('#!/bin/bash\necho "{} $#"; for a in "$@"; do echo "[$a]"; done\n'.format(name))
        script.chmod(0o755)
    launcher = tmp_path / "launch.sh"
    launcher.write_text("#!/bin/bash -e\n" + dag.ile_invocation_shell(str(tmp_path / "default"), fanout="1", exe_from_arg=True))
    launcher.chmod(0o755)
    args = ["--n-max", "10", '--fmin-template="a b"']
    if with_arg:
        args.insert(2, "--rift-ile-exe=" + str(tmp_path / "chosen"))
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    env.pop("RIFT_ILE_GPU_FANOUT", None)
    out = subprocess.run([str(launcher)] + args, capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert lines[0] == ("chosen 3" if with_arg else "default 3")
    assert lines[1:] == ["[--n-max]", "[10]", '[--fmin-template="a b"]']


def test_builders_opt_in_only_non_extr_jobs():
    # ILE_extr's converter depends on which executable ran: no builder may opt it in
    import glob
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    calls = []
    for path in glob.glob(os.path.join(here, "..", "bin", "*")):
        try:
            text = open(path).read()
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        calls += re.findall(r"write_ILE_sub_simple\((.*?)\)\n", text)
    opted = [c for c in calls if "ile_profiles=True" in c]
    assert {re.search(r"tag='([^']*)'", c).group(1) for c in opted} == {"ILE", "ILE_puff", "ILE_fetch", "ILE_seed"}
    assert all("extr" not in c.lower() for c in opted)


@pytest.mark.parametrize("container_universe", [False, True])
def test_integration_profiles_effective_job_ad(tmp_path, monkeypatch, container_universe):
    """The written submit file, and (where condor_submit exists) condor's parse of it."""
    import json
    job, sub, cmds = _profile_job(tmp_path, monkeypatch, container_universe=container_universe)
    written = _written_sub(job, sub)
    assert written["request_memory"] == cmds["request_memory"]
    submit = shutil.which("condor_submit")
    if submit:
        ad_path = tmp_path / "effective.ad"
        result = subprocess.run([submit, "-disable", "-dry-run", str(ad_path), str(sub)],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        ad = {}
        for line in ad_path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep:
                ad[key.strip()] = value.strip()
        assert ad["RequestMemory"].startswith("ifThenElse(")
        assert json.loads(ad["Arguments"]).split()[-1] == EXE_ARG
        assert "RIFT_ILE_EXE" not in ad.get("Environment", "")
        assert ad["RIFTILEExe"].startswith("ifThenElse(")
        if container_universe:
            assert "/" not in json.loads(ad["ContainerImage"])


@pytest.mark.parametrize("bad_image", ['42', '""', '"a b"', '"a,b"', 'nested.yaml'])
def test_invalid_cpu_image(tmp_path, bad_image):
    manifest = _write(tmp_path, ALL_OSDF_MANIFEST + f"cpu_image: {bad_image}\n")
    with pytest.raises(cm.ContainerManifestError, match="cpu_image"):
        cm.load_container_manifest(manifest)


@pytest.mark.parametrize("container_universe", [False, True])
@pytest.mark.parametrize("role", ["ILE", "CIP", "CALPILOT", "Calib_reweight"])
def test_dedicated_cpu_image_submit(tmp_path, monkeypatch, container_universe, role):
    from RIFT.misc import dag_utils_generic as dag

    cpu_image = "osdf:///igwn/sw/rift_cpu.sif"
    manifest = _write(tmp_path, ALL_OSDF_MANIFEST + f"cpu_image: {cpu_image}\n")
    parsed = cm.load_container_manifest(manifest)
    assert cpu_image not in cm.build_transfer_input_expr(parsed)
    assert "rift_cpu.sif" not in cm.build_container_image_select(parsed)
    assert cm.build_require_gpus_floor(parsed) == "Capability >= 3.0"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RIFT_CONTAINER_UNIVERSE", raising=False)
    if container_universe:
        monkeypatch.setenv("RIFT_CONTAINER_UNIVERSE", "1")

    common = dict(tag=role, exe="/usr/bin/true", log_dir=str(tmp_path) + "/",
                  use_singularity=True, singularity_image=manifest, transfer_files=[])
    if role == "ILE":
        job, sub = dag.write_ILE_sub_simple(cache_file="local.cache", arg_str="", **common)
    elif role == "CIP":
        job, sub = dag.write_CIP_sub(out_dir=str(tmp_path), arg_str="--no-plots", **common)
        with pytest.raises(cm.ContainerManifestError, match="GPU CIP"):
            dag.write_CIP_sub(out_dir=str(tmp_path), request_gpus=1, **common)
    elif role == "CALPILOT":
        job, sub = dag.write_calpilot_sub(
            request_gpu=False, working_directory=str(tmp_path),
            ile_args_file=str(tmp_path / "args_ile.txt"), **common
        )
    else:
        job, _ = _make_calibration_job(tmp_path, monkeypatch, manifest, container_universe)
        sub = job.get_sub_file()

    job.add_condor_cmd("macroiteration", "0")
    commands = _written_sub(job, sub)
    assert "require_gpus" not in commands
    assert "GPUs_Capability" not in commands.get("requirements", "")
    transfers = commands.get("transfer_input_files", "")
    assert "$$(" not in transfers
    assert "rift_ancient" not in transfers and "rift_modern" not in transfers
    if container_universe:
        assert commands["container_image"] == cpu_image
        assert cpu_image not in transfers
    else:
        assert commands["my.singularityimage"] == '"./rift_cpu.sif"'
        assert transfers.count(cpu_image) == 1

    submit = shutil.which("condor_submit")
    if submit and container_universe:
        ad_path = tmp_path / "effective.ad"
        result = subprocess.run(
            [submit, "-disable", "-dry-run", str(ad_path), str(sub)],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        ad = dict(
            (key.strip(), value.strip())
            for key, separator, value in (
                line.partition("=") for line in ad_path.read_text().splitlines()
            )
            if separator
        )
        assert ad["ContainerImage"] == '"rift_cpu.sif"'
        assert cpu_image in ad["TransferInput"]
        assert "$$(" not in ad["TransferInput"]
