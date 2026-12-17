"""Adaptive calibration through fitting, the native likelihood, and batch rejection."""

import json
import os
import re
import pickle
import subprocess
import sys
from types import SimpleNamespace

import bilby
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from RIFT.calmarg import postprocess
from test_calmarg_extra_args_transport import BIN, _build, _calibration_argv, _failure_text, _ini


def test_pseudo_pipe_routes_adaptive_calibration(tmp_path):
    extra = "--calibration-reweighting-initial-extra-args=--adaptive-calibration-seed 57"
    assert "--adaptive-calibration" not in _calibration_argv(tmp_path, "prior", [])
    argv = _calibration_argv(tmp_path, "adaptive", ["calibration-reweighting-adaptive=True"], [extra])
    assert "--adaptive-calibration" in argv
    assert argv[argv.index("--adaptive-calibration-seed") + 1] == "57"
    submit = (tmp_path / "adaptive" / "CAL_REWEIGHT_COMBINE.sub").read_text()
    assert "--adaptive-calibration --adaptive-expected-count" in submit


def test_pseudo_pipe_osg_pickle_stages_envelopes(tmp_path, monkeypatch):
    monkeypatch.setenv("SINGULARITY_RIFT_IMAGE", "/fake/rift.sif")
    monkeypatch.setenv("SINGULARITY_BASE_EXE_DIR", "/usr/bin/")
    dump = tmp_path / "input.pickle"
    dump.touch()
    envelopes = tmp_path / "envelopes"
    envelopes.mkdir()
    for ifo in ("H1", "L1"):
        (envelopes / f"{ifo}.txt").write_text(f"{ifo} calibration envelope\n")

    def setup(path):
        ini = _ini(path, [
            "calibration-reweighting-adaptive=True", "calibration-reweighting-osg=True",
        ])
        text = ini.read_text().replace("use_osg=False", "use_osg=True")
        text = text.replace("use_osg_file_transfer=False", "use_osg_file_transfer=True")
        text = text.replace("internal-truncate-files-for-osg-file-transfer=True",
                            "internal-truncate-files-for-osg-file-transfer=False")
        text = re.sub(r"^bilby-ini-file=.*\n", "", text, flags=re.M)
        ini.write_text(text)
        return ini

    out, run = _build(tmp_path, "osg_pickle", [
        "--bilby-pickle-file", str(dump), "--calibration-reweighting-envelope-directory",
        str(envelopes), "--ile-no-gpu", "--ile-sampler-method", "AV",
        "--n-output-samples-last", "5",
    ], setup)
    assert out.returncode == 0, _failure_text(out.stdout)
    submit = (run / "Calib_reweight.sub").read_text()
    assert "--adaptive-calibration" in submit
    assert "--time_marginalization" not in submit
    assert "./cal_envelopes" in submit and "transfer_output_files = weight_files" in submit
    assert "--start_index $(macrostartidx)" in submit
    assert "--adaptive-expected-count 5" in submit
    for envelope in envelopes.iterdir():
        assert (run / "cal_envelopes" / envelope.name).read_bytes() == envelope.read_bytes()
    merge = (run / "CAL_REWEIGHT_COMBINE.sub").read_text()
    assert "--adaptive-calibration --adaptive-expected-count 5" in merge


def test_independent_banks_match_large_prior_bank():
    """Compare evidence ratios and scientific summaries off the pilot rows."""
    target_center = np.array([1.8, -1.4, 0.4])
    widths = np.array([0.46, 0.53, 0.85])
    source = np.linspace(-1, 1, 25)

    def ll(x, center):
        return -0.5 * np.sum(((x - center) / widths)**2, axis=-1)

    rng = np.random.default_rng(180)
    prior = rng.normal(size=(250_000, 3))
    slope = np.array([0.7, 0.2, 0.15])
    centers = target_center + source[:, None] * slope
    truth = np.array([logsumexp(ll(prior, center)) - np.log(len(prior)) for center in centers])
    held_out = np.array([i for i in range(len(source)) if i not in (1, 8, 15, 21)])
    truth_weights = np.exp(truth - logsumexp(truth))
    relative_errors = []
    for seed in (132, 133, 134):
        pilot_seed, evaluation_seed = np.random.SeedSequence(seed).spawn(2)
        pilot = np.random.default_rng(pilot_seed).normal(size=(4000, 3))
        train_ll = np.array([ll(pilot, centers[i]) for i in (1, 8, 15, 21)])
        mean, cov, beta = postprocess.fit_from_pilot(pilot, train_ll, np.ones(3))
        assert 0 < beta < 1
        nodes, ratio = postprocess.draw_mixture(
            np.random.default_rng(evaluation_seed), 4000, np.zeros(3), np.ones(3), mean, cov)
        log_p = multivariate_normal.logpdf(nodes, np.zeros(3), np.eye(3))
        log_g = multivariate_normal.logpdf(nodes, mean, cov)
        np.testing.assert_allclose(ratio, log_p - np.logaddexp(
            np.log(0.10) + log_p, np.log(0.90) + log_g), atol=1e-12)
        checks = [postprocess.curve_statistics(ll(nodes, center), ratio) for center in centers]
        logs, ess, largest = np.asarray([item[:3] for item in checks]).T
        relative = (logs - truth)[held_out]
        relative_errors.append(relative - relative.mean())
        assert np.max(np.abs(logs - truth)) < 0.19
        assert np.all((ess >= 1) & (ess <= len(nodes)))
        assert np.all((largest > 0) & (largest <= 1))
        weights = np.exp(logs - logsumexp(logs))
        assert abs(np.sum(weights * source) - np.sum(truth_weights * source)) < 0.05
        assert abs(1 / np.sum(weights**2) - 1 / np.sum(truth_weights**2)) < 1.1
    assert np.max(np.std(relative_errors, axis=0, ddof=1)) < 0.07


def _input_files(directory):
    trigger = 1126259462.4
    ifos = bilby.gw.detector.InterferometerList(["H1"])
    ifo = ifos[0]
    ifo.minimum_frequency = 20
    ifo.maximum_frequency = 120
    ifo.set_strain_data_from_zero_noise(sampling_frequency=256, duration=4, start_time=trigger - 2)
    frequency = np.geomspace(16, 140, 21)
    envelope = directory / "H1.txt"
    np.savetxt(envelope, np.column_stack(
        [frequency, *[np.full_like(frequency, value) for value in (1.001, 0.002, .998, -.002, 1.004, .006)]]))
    dump = directory / "dump.pkl"
    metadata = dict(reference_frequency=20, waveform_approximant="IMRPhenomD",
                    trigger_time=trigger, calibration_correction_type="template",
                    spline_calibration_envelope_dict=json.dumps({"H1": str(envelope)}))
    # Equal source parameters except for sampled time, and a marker retained
    # through rejection. An unused RIFT diagnostic may be NaN.
    samples = directory / "samples.dat"
    posterior = pd.DataFrame(dict(m1=37., m2=31., a1x=0., a1y=0., a1z=0.1,
                                  a2x=0., a2y=0., a2z=0., lnL=0., ps=0., p=1.,
                                  time=[trigger, trigger + 0.055, trigger - 0.02],
                                  ra=2., dec=0.3, incl=0.5, phiorb=0.3, psi=0.15,
                                  distance=400., neff=np.nan, row_id=np.arange(3)))
    # Inject a real waveform to make the fixed-time likelihood distinguish the rows.
    parameters = dict(mass_1=37., mass_2=31., a_1=0.1, a_2=0., tilt_1=0., tilt_2=0.,
                      phi_12=0., phi_jl=0., luminosity_distance=400., theta_jn=0.5,
                      phase=0.3, geocent_time=trigger, ra=2., dec=0.3, psi=0.15)
    waveform = bilby.gw.WaveformGenerator(
        duration=4, sampling_frequency=256,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        waveform_arguments=dict(waveform_approximant="IMRPhenomD", minimum_frequency=20,
                                reference_frequency=20))
    ifo.calibration_model = bilby.gw.detector.calibration.Recalibrate()
    ifo.inject_signal(parameters, waveform_generator=waveform)
    ifo.calibration_model = bilby.gw.detector.calibration.CubicSpline(
        "recalib_H1_", 20, 120, 10)
    dump.write_bytes(pickle.dumps(SimpleNamespace(
        interferometers=ifos, meta_data={"command_line_args": metadata})))
    posterior.to_csv(samples, sep=" ", index=False, na_rep="nan")
    return samples, dump


def _run(argv, cwd, check=True):
    # Bilby's legacy multiprocessing reweighter requires fork for a script
    # without a multiprocessing main guard. Exercise the legacy path as shipped.
    entrypoint = ("import multiprocessing as mp, runpy, sys; "
                  "from bilby.core.utils import random; random.seed(29174); "
                  "mp.set_start_method('fork'); sys.argv.pop(0); "
                  "runpy.run_path(sys.argv[0], run_name='__main__')")
    out = subprocess.run([sys.executable, "-c", entrypoint, *map(str, argv)], cwd=cwd,
                         capture_output=True, text=True,
                         env={**os.environ, 'RIFT_LOWLATENCY': 'True'})
    if check:
        assert out.returncode == 0, out.stdout + out.stderr
    return out


def test_workers_retry_and_merge_at_saved_source_times(tmp_path):
    samples, dump = _input_files(tmp_path)
    worker = BIN / "calibration_reweighting.py"
    base = [worker, "--posterior_sample_file", samples, "--data_dump_file", dump,
            "--use_rift_samples", "True", "--fmin", "20", "--number_of_calibration_curves", "48"]

    # The legacy unbatched worker still creates its native bank, resume and outputs.
    _run(base, tmp_path)
    assert (tmp_path / "H1-None-_calibration_file.h5").is_file()
    resume = tmp_path / "reweighting_resume.dat"
    assert resume.is_file()
    baseline = np.loadtxt(tmp_path / "weights.dat")
    np.testing.assert_allclose(baseline, np.full(3, baseline[0]), rtol=1e-11)
    _run(base, tmp_path)
    np.testing.assert_allclose(np.loadtxt(tmp_path / "weights.dat"), baseline, rtol=1e-11)
    legacy_resume = resume.read_bytes()
    assert not (tmp_path / "adaptive_calibration.npz").exists()

    args = base[:-1] + ["1200", "--adaptive-calibration",
                        "--adaptive-calibration-pilot-curves", "1200", "--dump_cal_realization"]
    weights_dir = tmp_path / "weight_files"
    front_args = args + ["--start_index", 0, "--end_index", 2]
    tail_args = args + ["--start_index", 2, "--end_index", 4]
    _run(tail_args, tmp_path)
    tail = (weights_dir / "adaptive_s2.npz").read_bytes()
    _run(front_args, tmp_path)
    first = (weights_dir / "adaptive_s0.npz").read_bytes()
    _run(front_args, tmp_path)
    assert first == (weights_dir / "adaptive_s0.npz").read_bytes()

    # The saved times are the only parameter that can distinguish these two rows.
    with np.load(weights_dir / "adaptive_s0.npz") as batch0, np.load(weights_dir / "adaptive_s2.npz") as batch2:
        logs = np.concatenate([batch0["log_weights"], batch2["log_weights"]])
        assert abs(logs[0] - logs[1]) > 1e-4
        assert np.asarray(batch0["inner_ess"]).shape == (2,)
    large = tmp_path / "reference"
    large.mkdir()
    reference_samples = large / samples.name
    reference_samples.write_bytes(samples.read_bytes())
    reference = [str(reference_samples) if str(arg) == str(samples) else arg for arg in base]
    reference[reference.index("--number_of_calibration_curves") + 1] = "4000"
    _run(reference + ["--data-integration-window-half", "0"], large)
    np.testing.assert_allclose(logs, np.log(np.loadtxt(large / "weights.dat")), atol=0.24, rtol=0)

    merge = [BIN / "combine_weights_and_rejection_sample.py", samples, weights_dir,
             "--adaptive-calibration", "--adaptive-expected-count", "4"]
    _run(merge, tmp_path)
    np.testing.assert_allclose(np.loadtxt(tmp_path / "weights.dat"), np.exp(logs))
    output = pd.read_csv(tmp_path / "reweighted_posterior_samples.dat", sep=r"\s+")
    assert len(output) > 0
    assert "recalib_H1_amplitude_0" in output
    original = pd.read_csv(samples, sep=r"\s+").set_index("row_id")
    np.testing.assert_allclose(output.time, original.loc[output.row_id].time, rtol=0, atol=3e-7)
    assert output.neff.isna().all()

    _run(tail_args + ["--adaptive-calibration-seed", 7], tmp_path)
    failed = _run(merge, tmp_path, check=False)
    assert failed.returncode != 0 and "Incompatible adaptive calibration batch" in failed.stderr
    (weights_dir / "adaptive_s2.npz").write_bytes(tail)
    _run(merge, tmp_path)
    assert resume.read_bytes() == legacy_resume
    refused = _run(args + ["--data-integration-window-half", "0.1"], tmp_path, check=False)
    assert refused.returncode != 0 and "without time marginalization" in refused.stderr
    _run(args, tmp_path)
    assert (tmp_path / "adaptive_calibration.npz").is_file()
    assert resume.read_bytes() == legacy_resume



def test_adaptive_worker_clips_partial_final_batch(tmp_path, monkeypatch):
    # Split conda/pixi LAL packages expose their SWIG modules without metadata
    # for the optional lalsuite metapackage.
    (tmp_path / "sitecustomize.py").write_text(
        "from importlib import metadata\n"
        "original = metadata.version\n"
        "def version(name):\n"
        "    if name == 'lalsuite':\n"
        "        raise metadata.PackageNotFoundError(name)\n"
        "    return original(name)\n"
        "metadata.version = version\n"
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    samples, dump = _input_files(tmp_path)
    args = [BIN / "calibration_reweighting.py", "--posterior_sample_file", samples,
            "--data_dump_file", dump, "--use_rift_samples", "True", "--fmin", "20",
            "--adaptive-calibration", "--adaptive-calibration-pilot-curves", "32",
            "--number_of_calibration_curves", "32", "--adaptive-expected-count", "2"]
    _run(args + ["--start_index", 0, "--end_index", 1], tmp_path)
    _run(args + ["--start_index", 1, "--end_index", 3], tmp_path)
    # The collector produced all three rows, but the DAG requested only two.
    weights = tmp_path / "weight_files"
    with np.load(weights / "adaptive_s1.npz") as tail:
        assert len(tail["log_weights"]) == 1
        versions = json.loads(tail["identity"].item())["versions"]
        assert versions["lal"] and versions["lalsimulation"]
    _run([BIN / "combine_weights_and_rejection_sample.py", samples, weights,
          "--adaptive-calibration", "--adaptive-expected-count", "2"], tmp_path)
    assert len(np.loadtxt(tmp_path / "weights.dat")) == 2


def test_pseudo_pipe_osg_bilby_ini_stages_canonical_envelopes(tmp_path, monkeypatch):
    from test_calmarg_extra_args_transport import _shim_path_dir

    monkeypatch.setenv("SINGULARITY_RIFT_IMAGE", "/fake/rift.sif")
    monkeypatch.setenv("SINGULARITY_BASE_EXE_DIR", "/usr/bin/")
    stub = _shim_path_dir(tmp_path) / "bilby_pipe_generation"
    stub.write_text("#!/bin/sh\nexit 1\n")
    stub.chmod(0o755)

    def setup(path):
        ini = _ini(path, [
            "calibration-reweighting-adaptive=True", "calibration-reweighting-osg=True",
        ])
        text = ini.read_text().replace("use_osg=False", "use_osg=True")
        text = text.replace("use_osg_file_transfer=False", "use_osg_file_transfer=True")
        text = text.replace("internal-truncate-files-for-osg-file-transfer=True",
                            "internal-truncate-files-for-osg-file-transfer=False")
        ini.write_text(text)
        for detector in ("H1", "L1"):
            (path / "cal" / f"{detector}.dat").write_text(f"{detector} envelope\n")
        bilby_ini = path / "bilby.ini"
        text = re.sub(r"^data-dict\s*=.*$", "data-dict = {H1:/dev/null,L1:/dev/null}",
                      bilby_ini.read_text(), flags=re.M)
        text = re.sub(
            r"^spline-calibration-envelope-dict\s*=.*$",
            f"spline-calibration-envelope-dict = {{H1: {path}/cal/H1.dat, L1: {path}/cal/L1.dat}}",
            text, flags=re.M,
        )
        bilby_ini.write_text(text)
        return ini

    out, run = _build(tmp_path, "osg_bilby_ini", [
        "--ile-no-gpu", "--ile-sampler-method", "AV", "--n-output-samples-last", "5",
    ], setup)
    submit_path = run / "Calib_reweight.sub"
    assert out.returncode == 0 and submit_path.exists(), _failure_text(out.stdout)
    submit = submit_path.read_text()
    assert "--adaptive-calibration" in submit and "--time_marginalization" not in submit
    assert "./cal_envelopes" in submit and "transfer_output_files = weight_files" in submit
    assert "--adaptive-expected-count 5" in submit
    assert {path.name for path in (run / "cal_envelopes").iterdir()} == {"H1.txt", "L1.txt"}
    for ifo in ("H1", "L1"):
        assert (run / "cal_envelopes" / f"{ifo}.txt").read_text() == f"{ifo} envelope\n"
