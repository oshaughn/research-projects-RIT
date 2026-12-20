"""Synthetic vacuum BBH fixtures, no event data or scheduler needed."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from RIFT.misc import fit_check as fc


def test_allocation_and_shift():
    for shift in (0, 10000, -10000):
        p, stats = fc.combine(np.log([2., 1.]) + shift, np.array([0, 0, 1]),
                              np.array([1., 3., 1.]), np.array([2, 1]))
        np.testing.assert_allclose(p, [.2, .6, .2])
        assert stats["parent_ess"] == pytest.approx(1 / .68)
    for bad in ([0, 0], [1, np.inf], [np.nan, 0], [1, -1]):
        with pytest.raises(ValueError):
            fc.combine(np.zeros(2), np.arange(2), np.array(bad))


def test_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        fc.match(np.zeros((2, 8)), np.zeros((1, 8)))


@pytest.fixture
def run(tmp_path):
    n = 100
    rng = np.random.default_rng(23)
    x = rng.uniform(-.2, .2, (n, 8))
    x[:, :2] += [30, 20]
    cip = tmp_path / "iteration_0_cip"
    cip.mkdir()
    fields = "mass1 mass2 spin1x spin1y spin1z spin2x spin2y spin2z"
    columns = "".join(f'<Column Name="{name}"/>' for name in fields.split())
    with gzip.open(cip / "a.xml.gz", "wt") as stream:
        stream.write(f'<root><Table Name="sim_inspiral:table">{columns}<Stream>\n')
        np.savetxt(stream, x, delimiter=",")
        stream.write("</Stream></Table></root>")
    np.savetxt(cip / "a_lnL.dat", np.r_[np.zeros(n), 999.])
    np.savetxt(cip / "a+annotation_export.dat", [[n, n, n, n]])
    np.savetxt(tmp_path / "posterior_samples-1.dat", x[::-1], header=" ".join(fc.KEY))
    ile = np.column_stack([np.arange(n), x, np.zeros((n, 2)), np.ones((n, 2))])
    np.savetxt(tmp_path / "records", ile)
    fc.check(tmp_path, 1, tmp_path / "records", tmp_path)
    return tmp_path


def test_gate(run):
    marker = run / "marker"
    sample = run / "posterior_samples-1.dat"
    exe = Path(__file__).resolve().parents[1] / "bin/convergence_test_fit.py"
    cmd = [sys.executable, exe, "--samples", sample, "--samples", sample, "--iteration", "1",
           "--fit-report", run / "report.json", "--min-raw-fraction", "0.5", "--max-shift-mb", "2",
           "--method", "KS_1d", "--parameter", "m1", "--write-file-on-success", marker]
    assert subprocess.run(cmd).returncode == 1 and marker.exists()
    marker.unlink()
    assert subprocess.run(cmd + ["--threshold", "0"]).returncode == 0 and not marker.exists()
    report = json.loads((run / "report.json").read_text())
    report["raw_ess"] = 10
    (run / "report.json").write_text(json.dumps(report))
    assert subprocess.run(cmd).returncode == 0 and not marker.exists()
    with sample.open("a") as stream:
        stream.write("\n")
    assert subprocess.run(cmd).returncode == 2 and not marker.exists()


def test_final_draws(run):
    folder = run / "weight_files"
    folder.mkdir()
    x = np.loadtxt(run / "posterior_samples-1.dat")[:4]
    joint = np.column_stack([x, np.ones((4, 7))])
    np.savetxt(run / "extrinsic_posterior_samples.dat", joint, header=" ".join(fc.JOINT))
    np.savetxt(run / "weights.dat", [3, 1, 0, 0])
    for start in (2, 0):
        path = folder / f"weights_s{start}e{start+2}.dat"
        np.savetxt(path, [1, 3] if start == 0 else [0, 0])
        rows = pd.DataFrame(joint[start:start+2], columns=fc.JOINT)
        rows["lambda1"] = rows["lambda2"] = 0
        rows["recalib_H1_phase_0"] = [start, start+1]
        rows.to_csv(path.with_suffix(".extended_posterior"), sep=" ", index=False)
    dest = run / "out"
    dest.mkdir()
    args = (run, run / "report.json", 4, 10000, 47)
    with pytest.raises(ValueError, match="insufficient"):
        fc.draw(*args, 2, run)
    assert not (run / "reweighted_posterior_samples.dat").exists()
    fc.draw(*args, 1, dest)
    draws = pd.read_csv(dest / "reweighted_posterior_samples.dat", sep=" ")
    indices = np.load(dest / "indices.npy")
    assert len(draws) == 10000 and abs(indices.mean() - .75) < .02
    assert set(draws) == set(rows)
    np.testing.assert_array_equal(draws.recalib_H1_phase_0, indices)
    np.testing.assert_allclose(draws.m1, joint[indices, 0])
    with pytest.raises(ValueError, match="range"):
        fc.calibration(run, 3)
    rows.iloc[::-1].to_csv(path.with_suffix(".extended_posterior"), sep=" ", index=False)
    with pytest.raises(ValueError, match="misaligned"):
        fc.calibration(run, 4)
