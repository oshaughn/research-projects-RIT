"""Exercise the proposal, the live NoLoop callback and the serialized sky angles."""
import os
import subprocess
import sys
from pathlib import Path

import lal
import lal.series
import lalsimulation as lalsim
import numpy as np
import pytest
from igwn_ligolw import ligolw, lsctables, utils
from scipy.spatial import cKDTree

from RIFT import lalsimutils
from RIFT.likelihood.psi_j import psi_l_from_j

BIN = Path(__file__).resolve().parents[1] / "bin" / "integrate_likelihood_extrinsic_batchmode"


@pytest.fixture(scope="module")
def synthetic_fixture(tmp_path_factory):
    """Zero-strain H1 data, a local cache and a design PSD for a wiring check."""
    out = tmp_path_factory.mktemp("psi_j_fixture")
    start, duration, rate = 999999994, 8, 2048
    n = duration * rate
    ht = lal.CreateREAL8TimeSeries("Zero strain", lal.LIGOTimeGPS(start), 0., 1. / rate,
                                  lalsimutils.lsu_DimensionlessUnit, n)
    ht.data.data[:] = 0.
    frame = out / f"H-fake_strain-{start}-{duration}.gwf"
    lalsimutils.hoft_to_frame_data(str(frame), "H1:FAKE-STRAIN", ht)
    cache = out / "test.cache"
    cache.write_text(f"H fake_strain {start} {duration} file://localhost{frame}\n")
    psd = lal.CreateREAL8FrequencySeries("psd", lal.LIGOTimeGPS(0), 0., 1. / duration,
                                         lal.SecondUnit, n // 2 + 1)
    psd.data.data[:] = [lalsim.SimNoisePSDaLIGOZeroDetHighPower(f) if f > 1 else 1.
                        for f in np.arange(n // 2 + 1) / duration]
    path = out / "H1_psd.xml.gz"
    utils.write_filename(lal.series.make_psd_xmldoc({"H1": psd}), str(path))
    return ["--cache-file", str(cache), "--channel-name", "H1=FAKE-STRAIN",
            "--psd-file", f"H1={path}", "--event-time", str(start + 6),
            "--data-start-time", str(start), "--data-end-time", str(start + duration),
            "--l-max", "2", "--reference-freq", "40", "--fmin-template", "40",
            "--srate", str(rate), "--inv-spec-trunc-time", "0", "--sampler-method", "AV"]


def _driver_env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")


NOLOOP = ["--time-marginalization", "--vectorized", "--gpu", "--force-xpy"]


@pytest.mark.parametrize("extra, expected", [
    (["--sampler-method", "adaptive_cartesian_gpu"], "--sampler-method AV"),
    (["--psi", "0"], "full sampled psi"),
    (["--limit-psi", "0,1"], "full sampled psi"),
    (["--inclination", "0.4", "--inclination-cosine-sampler"], "inclination"),
    (["--no-adapt"], "no --no-adapt"),
    (["--internal-rotate-phase"], "no --internal-rotate-phase"),
    (["--reference-freq", "0"], "positive --reference-freq"),
    (["--approximant", "IMRPhenomXPHM"], "--internal-waveform-fd-L-frame"),
])
def test_psi_j_refuses_incompatible_coordinates(extra, expected):
    cmd = [sys.executable, str(BIN), *NOLOOP, "--event-time", "1000000000",
           "--mass1", "35", "--mass2", "30", "--sampler-method", "AV",
           "--sample-psi-j", *extra]
    proc = subprocess.run(cmd, env=_driver_env(), capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0
    assert "--sample-psi-j requires" in proc.stderr and expected in proc.stderr, proc.stderr


def test_psi_j_requires_phase_draw(tmp_path):
    table = tmp_path / "lookup.npz"
    np.savez(table, phase_marginalization=True)
    cmd = [sys.executable, str(BIN), *NOLOOP, "--event-time", "1000000000",
           "--sampler-method", "AV", "--sample-psi-j", "--distance-marginalization",
           "--distance-marginalization-lookup-table", str(table)]
    proc = subprocess.run(cmd, env=_driver_env(), capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0
    assert "--sample-psi-j requires explicit orbital phase" in proc.stderr, proc.stderr


@pytest.mark.parametrize("model,marginalize", [
    ("IMRPhenomXPHM", False),
    ("IMRPhenomXPHM", True),
    ("SEOBNRv5PHM", False),
])
def test_psi_j_reaches_likelihood_and_xml(synthetic_fixture, tmp_path, model, marginalize):
    """Replay one common draw. A neutral factor captures the physical angles."""
    if model == "SEOBNRv5PHM":
        pytest.importorskip("pyseobnr")
    p = lalsimutils.ChooseWaveformParams(
        m1=50 * lal.MSUN_SI, m2=8 * lal.MSUN_SI, s1x=.75, s1y=-.3,
        fref=40., fmin=40.)
    grid = str(tmp_path / "grid.xml.gz")
    lalsimutils.ChooseWaveformParams_array_to_xml([p], grid)
    p = lalsimutils.xml_to_ChooseWaveformParams_array(grid)[0]
    p.fref = p.fmin = 40.
    (tmp_path / "probe.py").write_text(
        "def angles(ra, dec, phase, incl, psi, dist, xpy):\n"
        "    xpy.save('angles.npy', xpy.column_stack([incl, phase, psi]))\n"
        "    return 0.0\n")
    env = _driver_env()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    common = []
    if marginalize:
        table = str(tmp_path / "lut.npz")
        # Only test the sampled angles in the distance-only callback. A flat
        # residual suffices on this zero-strain fixture.
        np.savez(table, phase_marginalization=False, bmax=1e6, bref=1.,
                 s_array=np.linspace(-64., 64., 16), t_array=np.linspace(0., 64., 16),
                 lnI_array=np.zeros((16, 16)))
        common = ["--distance-marginalization", "--distance-marginalization-lookup-table",
                  table, "--d-min", "10", "--d-max", "1500"]
    for name, extra in [("l", ["--force-adapt-all"]), ("j", ["--sample-psi-j"])]:
        work = tmp_path / name
        work.mkdir()
        cmd = [sys.executable, str(BIN), *synthetic_fixture, *NOLOOP, "--sim-xml", grid,
               "--internal-waveform-fd-L-frame", "--approximant", model,
               *(["--use-gwsignal"] if model == "SEOBNRv5PHM" else []),
               "--inclination-cosine-sampler", *common, "--seed", "19",
               "--n-max", "4096", "--n-chunk", "4096", "--n-eff", "100",
               "--save-samples", "--fairdraw-extrinsic-output", "--output-file", "out",
               "--supplementary-likelihood-factor-code", "probe",
               "--supplementary-likelihood-factor-function", "angles", *extra]
        proc = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=120)
        assert proc.returncode == 0 and (work / "out_0_.xml.gz").is_file(), proc.stdout[-4000:]

    l_draw = np.load(tmp_path / "l/angles.npy")
    j_draw = np.load(tmp_path / "j/angles.npy")
    np.testing.assert_allclose(j_draw[:, :2], l_draw[:, :2])
    expected = psi_l_from_j(p, *l_draw.T)
    assert not np.allclose(expected, l_draw[:, 2])
    np.testing.assert_allclose(j_draw[:, 2], expected)

    class Handler(ligolw.LIGOLWContentHandler):
        pass
    lsctables.use_in(Handler)
    doc = utils.load_filename(str(tmp_path / "j/out_0_.xml.gz"), contenthandler=Handler)
    rows = lsctables.SimInspiralTable.get_table(doc)
    assert len(rows) > 0
    exported = [(r.inclination, r.coa_phase, r.polarization) for r in rows]
    # XML angles have single precision. Every fair draw must match a physical triple.
    distances, _ = cKDTree(j_draw).query(exported)
    assert np.max(distances) < 2e-6


@pytest.mark.parametrize("projected", [False, True])
def test_equatorial_sky_pins_reach_likelihood_and_xml(synthetic_fixture, tmp_path, projected):
    """Two IFOs are essential: a single IFO disables network rotation anyway."""
    cmd = [sys.executable, str(BIN), *synthetic_fixture, *NOLOOP,
           "--mass1", "35", "--mass2", "30"]
    # These equal masses can round eta above 1/4 in SI. A failed J
    # computation can return exit 0, so require both output products.
    for flag in ("--mass1", "--mass2"):
        cmd[cmd.index(flag) + 1] = "29.5"
    # Reuse the H1 fixture and add a second zero-strain channel.
    cache_index = cmd.index("--cache-file") + 1
    psd_path = cmd[cmd.index("--psd-file") + 1].split("=", 1)[1]
    start = int(float(cmd[cmd.index("--data-start-time") + 1]))
    duration = int(float(cmd[cmd.index("--data-end-time") + 1])) - start
    rate = int(cmd[cmd.index("--srate") + 1])
    ht = lal.CreateREAL8TimeSeries("Zero strain", lal.LIGOTimeGPS(start), 0., 1. / rate,
                                  lalsimutils.lsu_DimensionlessUnit, duration * rate)
    ht.data.data[:] = 0.
    frame = tmp_path / f"L-fake_strain-{start}-{duration}.gwf"
    lalsimutils.hoft_to_frame_data(str(frame), "L1:FAKE-STRAIN", ht)
    cache = tmp_path / "network.cache"
    cache.write_text(Path(cmd[cache_index]).read_text().rstrip() +
                     f"\nL fake_strain {start} {duration} file://localhost{frame}\n")
    cmd[cache_index] = str(cache)
    psd = lal.series.read_psd_xmldoc(utils.load_filename(
        psd_path, contenthandler=lal.series.PSDContentHandler))["H1"]
    utils.write_filename(lal.series.make_psd_xmldoc({"L1": psd}), str(tmp_path / "L1.xml.gz"))
    (tmp_path / "pin_probe.py").write_text(
        "def sky(ra, dec, phase, incl, psi, dist, xpy):\n"
        "    xpy.save('sky.npy', xpy.column_stack([ra, dec]))\n"
        "    return 0.0\n")
    cmd += ["--channel-name", "L1=FAKE-STRAIN", "--psd-file", "L1=L1.xml.gz",
            "--approximant", "IMRPhenomXPHM", "--internal-waveform-fd-L-frame",
            "--internal-sky-network-coordinates", "--declination-cosine-sampler",
            "--right-ascension", "0", "--declination=-0.4",
            "--seed", "19", "--n-max", "4096", "--n-chunk", "4096", "--n-eff", "100",
            "--save-samples", "--fairdraw-extrinsic-output", "--output-file", "out",
            "--supplementary-likelihood-factor-code", "pin_probe",
            "--supplementary-likelihood-factor-function", "sky"]
    if projected:
        cmd.append("--sample-psi-j")
    env = _driver_env()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=120)
    assert proc.returncode == 0 and (tmp_path / "out_0_.xml.gz").is_file(), proc.stdout[-3000:]
    assert (tmp_path / "out_0_.dat").stat().st_size > 0
    sky = np.load(tmp_path / "sky.npy")
    np.testing.assert_allclose(sky[:, 0], 0., atol=1e-14)
    np.testing.assert_allclose(sky[:, 1], -.4)
    doc = utils.load_filename(str(tmp_path / "out_0_.xml.gz"),
                              contenthandler=ligolw.LIGOLWContentHandler)
    rows = lsctables.SimInspiralTable.get_table(doc)
    assert len(rows) > 0
    np.testing.assert_allclose([row.longitude for row in rows], 0., atol=1e-7)
    np.testing.assert_allclose([row.latitude for row in rows], -.4, atol=1e-7)
