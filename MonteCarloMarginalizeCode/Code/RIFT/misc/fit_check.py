"""Opt-in terminal fit check for classic vacuum BBH posterior draws.

Diagnostic conventions follow Stephen Green's rift_fitcheck. Only the raw
ratio enters the experimental finalizer. No Bilby reference is needed.
"""
import argparse
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import jensenshannon
from scipy.stats import genpareto

KEY = "m1 m2 a1x a1y a1z a2x a2y a2z".split()
JOINT = KEY + "ra dec time phiorb incl psi distance".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def probabilities(log_mass):
    x = np.asarray(log_mass, dtype=float)
    require(x.ndim == 1 and x.size and np.isfinite(x.max()), "invalid log mass")
    w = np.exp(x - x.max())
    return w / w.sum()


def ess(p):
    return float(1 / np.sum(p ** 2))


def fit_rows(directory):
    """Sorted worker + delivered ordinal defines the archive draw index."""
    blocks = []
    for path in sorted(directory.glob("*_lnL.dat")):
        stem = str(path)[:-len("_lnL.dat")]
        with gzip.open(stem + ".xml.gz") as stream:
            table = ET.parse(stream).find(".//Table[@Name='sim_inspiral:table']")
        names = [c.get("Name").split(":")[-1] for c in table.findall("Column")]
        columns = "mass1 mass2 spin1x spin1y spin1z spin2x spin2y spin2z".split()
        coords = np.loadtxt(table.find("Stream").text.strip().splitlines(),
                            delimiter=",", usecols=[names.index(k) for k in columns], ndmin=2)
        values = np.loadtxt(path, ndmin=2)
        annotation = np.loadtxt(stem + "+annotation_export.dat")
        requested, delivered = annotation[:2]
        require(values.shape[1] == 1 and len(coords) == delivered == min(requested, len(values)),
                f"inconsistent CIP export {path.name}")
        blocks.append(np.column_stack((coords, values[:len(coords)])))
    require(blocks, "no classic CIP exports")
    return np.vstack(blocks)


def match(source, target):
    # Approximate relative precision of real_4 serialization, regularized near zero.
    def transform(rows):
        return np.arcsinh(rows[:, :8] / 1e-5)

    distance, index = cKDTree(transform(source)).query(
        transform(target), k=2, p=np.inf, distance_upper_bound=4e-7)
    require(np.isfinite(distance[:, 0]).all() and np.isinf(distance[:, 1]).all(),
            "missing or ambiguous intrinsic coordinates")
    return index[:, 0]


def read_rows(path, columns, count=None):
    with path.open() as stream:
        names = stream.readline().lstrip("#").split()
        require(len(names) == len(set(names)), "duplicate fields")
        require(not set(names).intersection(("eccentricity", "ecc", "lambda1", "lambda2",
                                             "eos_index", "weights", "weight")),
                "expected unweighted vacuum BBH input")
        return np.loadtxt(stream, usecols=[names.index(k) for k in columns],
                          max_rows=count, ndmin=2)


def smooth(delta):
    """Green-style Pareto tail diagnostic only. Flat tails need no smoothing."""
    raw = probabilities(delta)
    size = int(min(len(raw) / 5, 3 * np.sqrt(len(raw))))
    order = np.argsort(delta)
    cutoff = raw[order[-size - 1]]
    tail = order[-size:]
    if not size or raw.max() == cutoff:
        return raw, None
    shape, _, scale = genpareto.fit(raw[tail] - cutoff, floc=0)
    quantiles = (np.arange(size) + 0.5) / size
    raw[tail] = np.minimum(raw.max(), cutoff + genpareto.ppf(quantiles, shape, scale=scale))
    return raw / raw.sum(), float(shape)


def diagnose(ile, delta):
    m1, m2, x, y, z, u, v, w = ile[:, :8].T
    require(np.all((m1 >= m2) & (m2 > 0)), "expected ordered positive masses")
    q = m2 / m1
    parameters = dict(mc=(m1*m2)**0.6 / (m1+m2)**0.2, q=q,
                      chi_eff=(z+q*w)/(1+q),
                      chi_p=np.maximum(np.hypot(x, y), q*(4*q+3)/(4+3*q)*np.hypot(u, v)),
                      a1=np.sqrt(x*x+y*y+z*z), a2=np.sqrt(u*u+v*v+w*w))
    raw = probabilities(delta)
    psis, shape = smooth(delta)
    rng = np.random.default_rng(1)
    nulls = [smooth(ile[:, 9] * rng.standard_normal(len(ile)))[0] for _ in range(5)]
    shifts, direct = {}, {}
    for name, data in parameters.items():
        lo, hi = np.percentile(np.tile(data, 2), [0.5, 99.5])
        bins = np.searchsorted(np.linspace(lo, hi, 33), data, side="right")
        counts = np.bincount(bins)

        def shift(weights):
            return float(1000 * jensenshannon(counts, np.bincount(bins, weights), base=2)**2)

        direct[name] = shift(psis)
        shifts[name] = direct[name] - float(np.median([shift(p) for p in nulls]))
    return dict(raw_ess=ess(raw), psis_ess=ess(psis), pareto_k=shape,
                raw_max_mass=float(raw.max()), residual_std=float(delta.std()),
                median_sigma=float(np.median(ile[:, 9])), shift_mb=shifts, direct_mb=direct)


def check(root, iteration, records, output):
    post = root / f"posterior_samples-{iteration}.dat"
    fit = fit_rows(root / f"iteration_{iteration-1}_cip")
    retained = read_rows(post, KEY)
    table = np.loadtxt(records, ndmin=2)
    require(table.shape[1] == 13 and len(table) and np.isfinite(table).all()
            and np.isfinite(fit).all() and (table[:, 10] >= 0).all(),
            "expected finite 13-column vacuum ILE records")
    ile = table[:, 1:11]
    worker = match(fit, retained)
    parent = match(retained, ile)
    for ids in (worker, parent):
        require(len(ids) == len(np.unique(ids)), "duplicate parent")
    fit_log = fit[worker[parent], 8]
    delta = ile[:, 8] - fit_log
    report = dict(schema=1, iteration=iteration, posterior_sha256=digest(post),
                  ile_sha256=digest(records), retained=len(retained), evaluated=len(ile),
                  **diagnose(ile, delta))
    np.savez(output / "parents.npz", coordinates=ile[:, :8], parent=parent,
             worker_row=worker[parent], fit=fit_log, ile=ile[:, 8], sigma=ile[:, 9], delta=delta)
    report["parents_sha256"] = digest(output / "parents.npz")
    (output / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


def gate(path, samples, iteration, minimum_fraction, maximum_shift):
    report = json.loads(Path(path).read_text())
    require(report["schema"] == 1 and report["iteration"] == iteration
            and report["posterior_sha256"] == digest(samples)
            and report["parents_sha256"] == digest(Path(path).with_name("parents.npz")),
            "stale fit report")
    n = report["retained"]
    shifts = report["shift_mb"]
    require(n > 0 and 0 < minimum_fraction <= 1 and 0 <= maximum_shift < np.inf
            and set(shifts) == {"mc", "q", "chi_eff", "chi_p", "a1", "a2"}
            and np.isfinite(list(shifts.values())).all()
            and 0 < report["raw_ess"] <= report["evaluated"] * (1 + 1e-12),
            "invalid gate settings or metrics")
    return (n == report["evaluated"] and report["raw_ess"] / n >= minimum_fraction
            and max(shifts.values()) <= maximum_shift)


def calibration(root, count):
    """Recover absolute, unnormalized classic weights and paired realizations."""
    import pandas as pd

    folder = root / "weight_files"
    files = {}
    for path in folder.glob("weights*.dat"):
        m = re.fullmatch(r"weights_s(\d+)e(\d+)\.dat", path.name)
        require(m, "expected absolute calibration ranges")
        key = tuple(map(int, m.groups()))
        require(key not in files, "duplicate batch")
        files[key] = path
    require(files and not list(folder.glob("tidal_weights*")) and not list(folder.glob("adaptive*")),
            "requires classic calibration batches")
    source = read_rows(root / "extrinsic_posterior_samples.dat", JOINT, count)
    require(len(source) == count, "short joint input")
    cursor = 0
    frames, weights = [], []
    for (start, end), path in sorted(files.items()):
        require(start == cursor < end <= count, "gap, overlap or unexpected calibration range")
        w = np.loadtxt(path, ndmin=2)
        require(w.shape == (end-start, 1) and np.isfinite(w).all() and (w >= 0).all(),
                "invalid calibration weights")
        rows = pd.read_csv(path.with_suffix(".extended_posterior"), sep=" ", float_precision="round_trip")
        require(len(rows) == len(w) and (not frames or set(rows) == set(frames[0])),
                "incompatible calibration rows")
        require(not set(rows).intersection(("weight", "weights", "log_weight", "log_weights")),
                "unexpected prior weighting")
        require((rows[["lambda1", "lambda2"]].to_numpy() == 0).all(), "non-vacuum input")
        diff = np.abs(rows[JOINT].to_numpy() - source[start:end])
        tolerance = np.full(len(JOINT), 1e-10)
        tolerance[JOINT.index("time")] = 1e-6
        require((diff <= tolerance).all(), f"misaligned calibration rows at {start}")
        require(np.isfinite(rows.to_numpy()[w[:, 0] > 0]).all(), "invalid positive-mass row")
        frames.append(rows)
        weights.append(w[:, 0])
        cursor = end
    require(cursor == count, "incomplete calibration ranges")
    weights = np.concatenate(weights)
    require(np.array_equal(np.sort(weights), np.sort(np.loadtxt(root / "weights.dat", ndmin=1))),
            "merged calibration weights disagree")
    return pd.concat(frames, ignore_index=True), weights


def combine(delta, parent, cal, allocation=None):
    """allocation is the original conditional draw budget, never observed counts."""
    require(np.all(np.isfinite(delta)) and np.all(np.isfinite(cal) & (cal >= 0))
            and parent.shape == cal.shape and np.issubdtype(parent.dtype, np.integer)
            and np.all((parent >= 0) & (parent < len(delta))), "invalid weight inputs")
    with np.errstate(divide="ignore"):
        log_mass = delta[parent] + np.log(cal)
    if allocation is not None:
        require(allocation.shape == delta.shape and np.all(np.isfinite(allocation) & (allocation > 0)),
                "invalid allocation")
        log_mass -= np.log(allocation[parent])
    p = probabilities(log_mass)
    return p, dict(row_ess=ess(p), parent_ess=ess(np.bincount(parent, weights=p)),
                   parents=len(np.unique(parent)), expected_rejection=1 / float(p.max()),
                   max_mass=float(p.max()))


def draw(root, report_path, count, size, seed, minimum, output):
    report = json.loads(report_path.read_text())
    n = report["evaluated"]
    require(n == report["retained"] and n > 0, "partial terminal coverage")
    post = root / f"posterior_samples-{report['iteration']}.dat"
    path = report_path.with_name("parents.npz")
    require(report["schema"] == 1 and digest(post) == report["posterior_sha256"]
            and digest(path) == report["parents_sha256"], "stale parent data")
    with np.load(path, allow_pickle=False) as data:
        coords, delta = data["coordinates"], data["delta"]
    require(coords.shape == (n, 8) and delta.shape == (n,), "invalid parent table")
    rows, cal = calibration(root, count)
    parent = match(coords, rows[KEY].to_numpy())
    p, stats = combine(delta, parent, cal)
    stats.update(count=count, draws=size, seed=seed, min_parent_ess=minimum,
                 report_sha256=digest(report_path), schema=1, factors=["raw_fit", "calibration"])
    np.savez(output / "audit.npz", parent=parent, calibration=cal, probability=p)
    (output / "summary.json").write_text(json.dumps(stats, allow_nan=False, indent=2))
    require(0 < minimum <= stats["parent_ess"], "insufficient parent ESS")
    require(size > 0, "invalid draw count")
    selected = np.random.default_rng(seed).choice(count, size=size, replace=True, p=p)
    np.save(output / "indices.npy", selected)
    rows.iloc[selected].to_csv(output / "reweighted_posterior_samples.dat", index=False, sep=" ")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, help="new directory, never the run itself")
    modes = parser.add_subparsers(dest="mode", required=True)
    test = modes.add_parser("report")
    test.add_argument("--iteration", type=int, required=True)
    test.add_argument("--ile-records", required=True, type=Path,
                      help="concatenated classic terminal EXTR marginal records")
    final = modes.add_parser("draw", help="experimental raw fit times calibration")
    final.add_argument("--report", type=Path, required=True)
    final.add_argument("--confirm-matched-vacuum-equal-allocation", action="store_true", required=True,
                       help="confirm same measure, ordinary posterior, uniform thinning and matched calibration")
    for name in ("count", "draws", "seed", "min-parent-ess"):
        final.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    if args.mode == "report":
        result = check(args.root, args.iteration, args.ile_records, args.output)
    else:
        result = draw(args.root, args.report, args.count, args.draws, args.seed,
                      args.min_parent_ess, args.output)
    print(json.dumps(result, allow_nan=False))
