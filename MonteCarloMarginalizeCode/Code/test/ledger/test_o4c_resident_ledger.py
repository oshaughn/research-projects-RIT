"""O4c resident ledger tests: tides, OSG container_manifest, add-extrinsic, and BasicIteration."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ledger_common import CODE, run_bounded
from RIFT import lalsimutils
from RIFT.ledger import controller, extrinsic, ospool, proposal, rundir, space
from RIFT.ledger.backends import list_backends
from RIFT.ledger.backends._cpu_precompute import _make_waveform_params
from RIFT.ledger.backends._sky_proposal import pilot_items_for_lease, plan_pilot_rows


def test_o4c_backends_exclude_jax():
    assert list_backends() == ["cupy-noloop-2dsky", "fake"]


def test_tidal_box_grid_and_lambda_tilde_parity():
    box = space.Box([1.1, 1.4], [0.20, 0.25], 0.05, lambda1_range=[0.0, 5000.0], lambda2_range=[0.0, 5000.0])
    assert box.has_tides and box.b_uniforms == 6 and len(box.grid_columns) == 10
    reloaded = space.Box.from_json(box.to_json())
    assert reloaded.has_tides and reloaded.lambda1_range == (0.0, 5000.0) and reloaded.lambda2_range == (0.0, 5000.0)

    prop = proposal.PriorProposal(box, seed=42)
    pl = proposal.draw_plan(prop, box, n_streams=2, lo=0, hi=16)
    g = pl["grid"][pl["ok"]]
    assert g.shape[1] == 10
    a2, b2 = space.from_grid(g)
    np.testing.assert_allclose(space.to_grid(a2, b2), g, rtol=1e-12, atol=1e-12)

    s = space.summaries(g)
    ref_lt, ref_dlt = lalsimutils.tidal_lambda_tilde(g[:, 0], g[:, 1], g[:, 8], g[:, 9])
    np.testing.assert_allclose(s["lambda_tilde"], ref_lt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s["delta_lambda_tilde"], ref_dlt, rtol=1e-12, atol=1e-12)


def test_pilot_10col_nsbh_bundle_and_refusals(tmp_path):
    run_dir = tmp_path / "pilot10"
    box = space.Box([1.1, 1.4], [0.20, 0.25], 0.05, lambda1_range=[0.0, 5000.0], lambda2_range=[0.0, 5000.0])
    controller.init(str(run_dir), box, learn_per_stream=8, frozen_per_stream=8)
    r = controller.Run(str(run_dir))
    os.makedirs(r.p("plans"), exist_ok=True)
    pl = r.plan(1, proposal.PriorProposal(box, seed=7), 8)
    want = [tuple(float(x) for x in g) for g in pl["grid"][pl["ok"]][:4]]
    got = plan_pilot_rows(str(run_dir), 1, 4)
    assert got == want and all(len(row) == 10 for row in got)
    items = pilot_items_for_lease(want, len(want), got, 4, lambda i: f"lease-{i}", lambda row: "recomputed", lambda: False)
    assert [x[1] for x in items] == [f"lease-{i}" for i in range(4)]

    cfg = dict(approx="IMRPhenomPv2_NRTidalv2", ampO=-1, phaseO=7, taper=0,
               fmin_template=20.0, reference_freq=100.0, event_time=1126259462.4)
    p10 = _make_waveform_params([1.4, 1.3, 0.0, 0.0, 0.01, 0.0, 0.0, -0.01, 420.5, 610.25], cfg, 1.0 / 4096.0, 1.0 / 32.0)
    assert p10.lambda1 == pytest.approx(420.5) and p10.lambda2 == pytest.approx(610.25)

    common = [
        "--mc-range", "[1.15,1.25]", "--eta-range", "[0.20,0.25]", "--chi-max", "0.05",
        "--use-precessing", "--parameter", "mc", "--parameter", "delta_mc",
        "--parameter", "chi1", "--parameter", "chi2", "--parameter", "cos_theta1",
        "--parameter", "cos_theta2", "--parameter", "phi1", "--parameter", "phi2",
    ]
    nsbh = rundir.box_from_cip_tokens(common + ["--input-tides", "--parameter", "lambda2", "--lambda-max", "5000"])
    assert nsbh.has_tides and nsbh.lambda1_range == (0.0, 0.0) and nsbh.lambda2_range == (0.01, 5000.0)
    bns_dflt = rundir.box_from_cip_tokens(common + ["--input-tides", "--parameter", "lambda1", "--parameter", "lambda2"])
    assert bns_dflt.has_tides and bns_dflt.lambda1_range == (0.01, 4000.0) and bns_dflt.lambda2_range == (0.01, 4000.0)
    assert not rundir.box_from_cip_tokens(common + ["--lambda-max", "5000"]).has_tides


def test_ospool_container_manifest_and_deferred_bundle(tmp_path):
    run_dir = tmp_path / "osg_run"
    run_dir.mkdir()
    manifest = tmp_path / "family.yaml"
    manifest.write_text(
        "version: 1\ncapability_attr: GPUs_Capability\nfallback: cpu\ncontainers:\n"
        "- label: cpu\n  image: osdf:///igwn/rift-cpu.sif\n"
        "- label: legacy\n  image: osdf:///igwn/rift-cuda118.sif\n  cuda_capability_min: 6.1\n  cuda_capability_max: 9\n"
        "- label: modern\n  image: osdf:///igwn/rift-cuda128.sif\n  cuda_capability_min: 9\n  cuda_capability_max: 12.1\n"
    )
    (run_dir / "engine.json").write_text(json.dumps(dict(
        mode="resident", backend="fake", cwd=str(run_dir), ile_args=["--cache-file", "local.cache"]
    )))
    out = ospool.write_submit(
        str(run_dir), fleet=2, image=str(manifest), defer_bundle_if_missing=True,
        accounting_group="cit.rift", accounting_group_user="richard.oshaughnessy",
        pools="IGWN", flock_local=False, online_cbc_iir_gpu=False, container_is_common=False,
    )
    sub = open(out["submit"]).read()
    assert "universe                = container" in sub
    assert "MY.TransferInput" in sub and "osdf:///igwn/rift-cuda128.sif" in sub
    assert "+POOLS                  = \"IGWN\"" in sub
    assert "GlobalMemoryMb >= 15000" in sub and "Capability >= 6.1" in sub
    pilot_sh = open(out["wrapper"]).read()
    assert "CUDA_PATH" in pilot_sh and "cuda_nvrtc/lib" in pilot_sh and "LD_LIBRARY_PATH" in pilot_sh
    (run_dir / "local.cache").write_text("")
    res = run_bounded(["bash", out["bundle_pre"]], cwd=str(run_dir), env={"PATH": os.environ["PATH"]},
                      text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert res.returncode == 0 and os.path.isfile(out["event_bundle"]), res.stdout


def test_o4c_pseudo_pipe_ledger_run_with_extrinsic_and_osg(tmp_path):
    repo = os.path.abspath(os.path.join(CODE, os.pardir, os.pardir))
    ref_ini = os.path.join(repo, ".travis", "ref_ini", "GW150914.ini")
    ref_coinc = os.path.join(repo, ".travis", "ref_ini", "coinc.xml")
    text = open(ref_ini).read()
    for flag in ("use_osg_file_transfer", "use_osg_cip", "batch-extrinsic", "add-extrinsic-time-resampling",
                 "internal-use-rescaled-transverse-spin-coordinates", "internal-ile-auto-logarithm-offset"):
        text = text.replace(flag + "=True", flag + "=False")
    text = text.replace('internal-ile-request-disk="4M"', 'internal-ile-request-disk="8G"')
    non_av_ini = tmp_path / "non_av.ini"
    non_av_ini.write_text(text)
    av_ini = tmp_path / "av.ini"
    av_ini.write_text(text.replace('ile-sampler-method="adaptive_cartesian_gpu"', 'ile-sampler-method="AV"'))
    (tmp_path / "empty.cache").write_text("")
    manifest = tmp_path / "family.yaml"
    manifest.write_text(
        "version: 1\ncapability_attr: GPUs_Capability\nfallback: cpu\ncontainers:\n"
        "- label: cpu\n  image: osdf:///igwn/rift-cpu.sif\n"
        "- label: modern\n  image: osdf:///igwn/rift-cuda128.sif\n  cuda_capability_min: 9\n  cuda_capability_max: 12.1\n"
    )
    shim = tmp_path / "shim"
    shim.mkdir(exist_ok=True)
    if not (shim / "python").exists():
        (shim / "python").symlink_to(sys.executable)
    env = dict(os.environ, PYTHONPATH=CODE, RIFT_LOWLATENCY="True", OMP_NUM_THREADS="1",
               PATH=os.pathsep.join([str(shim), os.path.join(CODE, "bin"), os.path.dirname(sys.executable), os.environ.get("PATH", "")]),
               GW_SURROGATE="", SINGULARITY_RIFT_IMAGE=str(manifest),
               LIGO_ACCOUNTING="cit.rift", LIGO_USER_NAME="richard.oshaughnessy")
    common = [
        sys.executable, os.path.join(CODE, "bin", "util_RIFT_pseudo_pipe.py"),
        "--use-coinc", ref_coinc, "--fake-data-cache", str(tmp_path / "empty.cache"),
        "--skip-reproducibility", "--ledger-run",
    ]
    run1 = tmp_path / "o4c_osg_extr"
    out1 = run_bounded(common + ["--use-ini", str(av_ini), "--use-rundir", str(run1),
                                 "--ledger-run-pilots", "2"],
                       cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert out1.returncode == 0, out1.stdout[-3000:]
    eng = json.load(open(run1 / "ledger" / "engine.json"))
    assert eng["backend"] == "cupy-noloop-2dsky" and eng["extrinsic_draws"] == 4
    cfg = json.load(open(run1 / "ledger" / "config.json"))
    assert cfg["extrinsic_required"] is True
    pilot_sub = open(run1 / "ledger" / "ospool" / "pilot.sub").read()
    assert "rift-cuda128.sif" in pilot_sub and "MY.TransferInput" in pilot_sub
    dag = open(run1 / "marginalize_intrinsic_parameters_BasicIterationWorkflow.dag").read()
    assert "JOB ledger_station" in dag and "ABORT-DAG-ON ledger_station 5 RETURN 5" in dag

    # Refuses non-AV sampler
    bad = run_bounded(common + ["--use-ini", str(non_av_ini), "--use-rundir", str(tmp_path / "no_av")],
                      cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert bad.returncode != 0 and "--ledger-run on rift_O4c requires --ile-sampler-method AV" in bad.stdout

    # Refuses --ile-no-gpu with --use-osg / --add-extrinsic and with --resident-backend=cupy-noloop-2dsky
    bad_nogpu = run_bounded(common + ["--use-ini", str(av_ini), "--use-rundir", str(tmp_path / "no_gpu"), "--ile-no-gpu"],
                            cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert bad_nogpu.returncode != 0 and "requires GPUs" in bad_nogpu.stdout
    local_av_ini = tmp_path / "local_av.ini"
    local_av_ini.write_text(av_ini.read_text().replace("use_osg=True", "use_osg=False").replace("add-extrinsic=True", "add-extrinsic=False"))
    bad_nogpu_eq = run_bounded(
        common + ["--use-ini", str(local_av_ini), "--use-rundir", str(tmp_path / "no_gpu_eq"),
                  "--ile-no-gpu", "--ledger-run-args=--resident-backend=cupy-noloop-2dsky"],
        cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert bad_nogpu_eq.returncode != 0 and "requires GPUs" in bad_nogpu_eq.stdout


def test_o4c_time_interp_seeding_and_cupy_guards():
    from RIFT.integrators import seeding
    from RIFT.ledger.backends._cpu_precompute import TIME_INTERP_CHOICES, TIME_INTERP_DEFAULT, _resolve_time_interp
    from RIFT.likelihood import vectorized_general_tools as vgt

    assert TIME_INTERP_CHOICES == ("nearest", "cubic") and TIME_INTERP_DEFAULT == "nearest"
    assert _resolve_time_interp(None, 1) == "nearest"
    assert _resolve_time_interp(None, 2) == "cubic"
    with pytest.raises(ValueError, match="nearest\\|cubic"):
        _resolve_time_interp("sinc", 1)

    status = seeding.seed_everything(7, verbose=False)
    if not hasattr(vgt, "DETERMINISTIC_REDUCTIONS"):
        assert status["gpu_reductions"] == "unsupported"
        assert not hasattr(vgt, "DETERMINISTIC_REDUCTIONS")


def test_o4c_osg_resume_refuses_mismatched_config(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    ile = work / "args_ile.txt"
    ile.write_text("--time-marginalization --vectorized --gpu --force-xpy --sampler-method AV --cache-file local.cache\n")
    cip = work / "args_cip_list.txt"
    cip_base = (
        "1 --mc-range {mc} --eta-range [0.20,0.25] --chi-max 0.05 --use-precessing "
        "--parameter mc --parameter delta_mc --parameter chi1 --parameter chi2 "
        "--parameter cos_theta1 --parameter cos_theta2 --parameter phi1 --parameter phi2\n"
    )
    cip.write_text(cip_base.format(mc="[1.15,1.25]"))
    kw = dict(ile_args_file=str(ile), prior_args_file=str(cip),
              ile_exe=os.path.join(CODE, "bin", "integrate_likelihood_extrinsic_batchmode"),
              use_osg=True, add_extrinsic=False, raw_args="--resident-backend fake",
              singularity_image="vanilla")
    rundir.write_basic_ledger_workflow(str(work), **kw)
    rundir.write_basic_ledger_workflow(str(work), **kw)
    cip.write_text(cip_base.format(mc="[1.15,1.35]"))
    with pytest.raises(SystemExit, match="incompatible.*box"):
        rundir.write_basic_ledger_workflow(str(work), **kw)
    cip.write_text(cip_base.format(mc="[1.15,1.25]"))
    with pytest.raises(SystemExit, match="incompatible.*extrinsic_required"):
        rundir.write_basic_ledger_workflow(str(work), **{**kw, "add_extrinsic": True, "raw_args": ""})


def test_o4c_extrinsic_required_blocks_missing_or_corrupt_sidecars(tmp_path):
    from RIFT.ledger import extrinsic
    run_dir = tmp_path / "extr_req"
    env = dict(os.environ, PYTHONPATH=CODE, OMP_NUM_THREADS="1")
    cmd = [
        sys.executable, os.path.join(CODE, "bin", "rift-run"),
        "--run-dir", str(run_dir), "--resident-backend", "fake",
        "--mc-range", "[21.4,42.0]", "--eta-range", "[0.0454,0.25]", "--chi-max", "0.99",
        "--set", "learn_per_stream=40", "--set", "frozen_per_stream=60",
        "--set", "target_n_eff=80", "--set", "lnz_tol=0.2", "--set", "min_bin_n_eff=0",
    ]
    out = run_bounded(cmd, cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert out.returncode == 0, out.stdout[-2000:]
    # With extrinsic_required=True and no sidecars, controller must refuse certification
    run = controller.Run(str(run_dir))
    run.cfg["extrinsic_required"] = True
    rows, stat = run.ledger()
    hist = controller.load_history(run, run.artifacts(), rows)
    cert, tables = controller.certificate(run, hist, rows, stat)
    assert cert["stop"] is True and extrinsic.EXTRINSIC_TABLE not in tables and cert["certified"] is False
    # Corrupt sidecar on the ACTUAL frozen version must fail closed
    frozen_v = len(hist)
    (run_dir / "ledger" / ("extr-v%02d-n0001.jsonl" % frozen_v)).write_text("{not valid json\n")
    with pytest.raises(SystemExit, match="bad line"):
        controller.certificate(run, hist, rows, stat)
    # End-to-end: fake backend with extrinsic_required=true must terminate FAILED (not loop re-leasing)
    env = dict(os.environ, PYTHONPATH=CODE, OMP_NUM_THREADS="1")
    fail_dir = tmp_path / "extr_req_e2e"
    fail_cmd = [
        sys.executable, os.path.join(CODE, "bin", "rift-run"),
        "--run-dir", str(fail_dir), "--resident-backend", "fake",
        "--mc-range", "[21.4,42.0]", "--eta-range", "[0.0454,0.25]", "--chi-max", "0.99",
        "--set", "learn_per_stream=40", "--set", "frozen_per_stream=60",
        "--set", "target_n_eff=80", "--set", "lnz_tol=0.2", "--set", "min_bin_n_eff=0",
        "--set", "extrinsic_required=true",
    ]
    res_fail = run_bounded(fail_cmd, cwd=str(tmp_path), env=env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert res_fail.returncode != 0 or json.load(open(fail_dir / "HEAD.json"))["state"] == "FAILED"
    assert json.load(open(fail_dir / "HEAD.json"))["state"] == "FAILED"
    assert json.load(open(fail_dir / "certificate.json"))["certified"] is False

    # Restart via inproc or spool must refuse mismatched prior or --set overrides,
    # and match first_start's last-value-wins semantics for repeated --set keys.
    for tr in ("inproc", "spool"):
        bad_mc = run_bounded([
            sys.executable, os.path.join(CODE, "bin", "rift-run"), "--transport", tr,
            "--run-dir", str(run_dir), "--mc-range", "[1.15,1.35]",
        ], cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert bad_mc.returncode != 0 and "mc_range" in bad_mc.stdout
        bad_extr = run_bounded([
            sys.executable, os.path.join(CODE, "bin", "rift-run"), "--transport", tr,
            "--run-dir", str(run_dir), "--set", "extrinsic_required=true",
        ], cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert bad_extr.returncode != 0 and "extrinsic_required" in bad_extr.stdout
    ok_dup = run_bounded([
        sys.executable, os.path.join(CODE, "bin", "rift-run"), "--transport", "inproc",
        "--run-dir", str(run_dir), "--set", "learn_per_stream=10", "--set", "learn_per_stream=40",
    ], cwd=str(tmp_path), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert ok_dup.returncode == 0, ok_dup.stdout[-2000:]

    # resolve_ledger_run_args propagates --set extrinsic_required=true and refuses false even with duplicate --set
    _, extr_toks = rundir.resolve_ledger_run_args("", add_extrinsic=True, use_osg=False, pilots=1)
    assert "--set" in extr_toks and "extrinsic_required=true" in extr_toks
    with pytest.raises(SystemExit, match="extrinsic_required=false"):
        rundir.resolve_ledger_run_args("--set extrinsic_required=false --set learn_per_stream=40",
                                       add_extrinsic=True, use_osg=False, pilots=1)


def test_o4c_extrinsic_posterior_matches_calibration_reweighting_reader(tmp_path):
    """Verify extrinsic_posterior_samples.dat parses cleanly through calibration_reweighting.py's reader."""
    from RIFT.ledger import extrinsic
    import pandas as pd

    key_swap = {
        "m1": "mass_1", "m2": "mass_2", "a1x": "spin_1x", "a1y": "spin_1y", "a1z": "spin_1z",
        "a2x": "spin_2x", "a2y": "spin_2y", "a2z": "spin_2z", "incl": "iota", "time": "geocent_time",
        "phiorb": "phase", "p": "log_prior", "distance": "luminosity_distance",
        "lambda1": "lambda_1", "lambda2": "lambda_2",
    }
    rec = [dict(ra=[1.2], dec=[-0.5], tgeo=[0.002], phiorb=[0.2], incl=[0.6], psi=[0.3], dist=[400.0], lnL_draw=[250.0])]
    for name, grid, expect_tides in (
        ("bbh", np.array([[36.0, 29.0, 0.0, 0.0, 0.1, 0.0, 0.0, -0.1]]), False),
        ("bns", np.array([[1.4, 1.3, 0.0, 0.0, 0.01, 0.0, 0.0, -0.01, 400.0, 600.0]]), True),
    ):
        text, _, _ = extrinsic.posterior_table(
            grid, rec, np.array([0.0]), n_out=2, rng=np.random.default_rng(7),
            event_time=1126259462.391, n_eff=50.0,
        )
        p = tmp_path / f"{name}_extrinsic_posterior_samples.dat"
        p.write_text(text)
        # Exact loader from bin/calibration_reweighting.py:306-335
        df = pd.DataFrame(np.genfromtxt(str(p), names=True, ndmin=1))
        assert len(df) == 2 and "time" in df and "lnL" in df and "ps" in df
        df = df.drop(columns=["lnL", "ps"]).rename(columns=key_swap)
        req = {"mass_1", "mass_2", "spin_1x", "spin_1y", "spin_1z", "spin_2x", "spin_2y", "spin_2z",
               "iota", "geocent_time", "phase", "luminosity_distance", "ra", "dec", "psi"}
        assert req <= set(df.columns)
        assert np.allclose(df["geocent_time"], 1126259462.393)
        assert np.allclose(df["luminosity_distance"], 400.0)
        if expect_tides:
            assert {"lambda_1", "lambda_2"} <= set(df.columns)
            assert np.allclose(df["lambda_1"], 400.0) and np.allclose(df["lambda_2"], 600.0)


def test_restart_validates_only_effective_settings(tmp_path, monkeypatch):
    import runpy

    cli = runpy.run_path(os.path.join(CODE, "bin", "rift-run"))
    args = ["rift-run", "--run-dir", str(tmp_path / "restart"), "--resident-backend", "fake",
            "--mc-range", "[21.4,42.0]", "--eta-range", "[0.0454,0.25]", "--chi-max", "0.99",
            "--set", "learn_per_stream=invalid", "--set", "learn_per_stream=5"]
    monkeypatch.setattr(sys, "argv", args)
    opts = cli["parse"]()
    cli["first_start"](opts)
    cli["check_existing_config"](opts)
    for last in ("invalid", "7"):
        monkeypatch.setattr(sys, "argv", args + ["--set", "learn_per_stream=" + last])
        with pytest.raises(SystemExit, match="learn_per_stream"):
            cli["check_existing_config"](cli["parse"]())
