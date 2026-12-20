"""Extrinsic draws of a ledger run: the per-row sidecar and the joint posterior table.

A resident backend asked for K extrinsic draws per row (engine.json `extrinsic_draws`)
evaluates each row of a frozen version as before and keeps K draws from the row's own
importance weights, made by a weighted reservoir over the row's tiles
(:func:`reservoir_step`).  Time and distance, which the row integrates out analytically,
are then drawn from their conditional posterior at each kept sky and orientation point
(:func:`draw_time`, then :func:`draw_distance`).  The draws go to a sidecar beside the row's shard,
``ledger/extr-vNN-nKKKK.jsonl`` for ``ledger/shard-vNN-nKKKK.jsonl``, one line per row,
written before the row's line.

Why the joint samples are the posterior.  A row's ln L is ln Lhat, Lhat = (1/n) sum_i w_i,
the mean of its importance weights w_i over its n extrinsic draws theta_i.  The frozen
round weights the row by Lhat p/q.  Draw j of the row is theta_i with probability
w_i / sum w.  So the pair (row, draw j) carries the measure (p/q) (1/n) sum_i w_i
delta(theta_i), whose expectation over the row's draws is p(lambda) L(lambda, theta)
d theta: the joint posterior times Z, with no 1/n bias.  This is the pseudo-marginal
argument; it needs the draws to come from the same weights as the row's ln L, which the
reservoir guarantees.  K draws of one row are independent given the row's draws.
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

SIDECAR_PREFIX = "extr-"
# Per-draw fields of a sidecar line, in the order of the posterior table's extrinsic columns.
DRAW_FIELDS = ("ra", "dec", "tgeo", "phiorb", "incl", "psi", "dist", "lnL_draw")
# A draw whose distance density on the sampling grid integrates to a ln value this far from the
# backend's distance lookup table was drawn under another prior or range: the table refuses it.
DIST_CHECK_MAX = 0.05
# The columns of RIFT's extrinsic posterior file, as convert_output_format_ile2inference writes it
# with --convention LI --export-cosmology (the production extrinsic stage).
POSTERIOR_HEADER = ("m1 m2 a1x a1y a1z a2x a2y a2z mc eta ra dec time phiorb incl psi distance Npts lnL p ps neff "
                    "mtotal q chi_eff chi_p m1_source m2_source mc_source mtotal_source redshift")
MAX_DRAWS = 64
N_GRID_MAX = 1_000_001
EXTRINSIC_TABLE = "extrinsic_posterior_samples.dat"


def sidecar_path(shard_path: str) -> str:
    """``.../shard-X.jsonl`` -> ``.../extr-X.jsonl``; any other name gets the prefix."""
    d, b = os.path.split(shard_path)
    return os.path.join(d, SIDECAR_PREFIX + (b[len("shard-"):] if b.startswith("shard-") else b))


def validate_draws(k) -> int | None:
    """The engine setting `extrinsic_draws`: None (off) or an integer in [1, MAX_DRAWS]."""
    if k is None:
        return None
    if isinstance(k, bool) or float(k) != int(float(k)) or not 1 <= int(float(k)) <= MAX_DRAWS:
        raise ValueError(f"extrinsic_draws must be an integer in [1, {MAX_DRAWS}] or None, got {k!r} (fail-closed)")
    return int(float(k))


def reservoir_step(rng: np.random.Generator, k: int, s_old: float, wc, xp=np):
    """One tile of a weighted reservoir of k independent slots.

    ``wc`` are the tile's weights and ``s_old`` the summed weight of the earlier tiles, in one
    common scale.  Each slot moves to a draw of this tile with probability
    s_tile / (s_old + s_tile), and the draw is chosen with probability proportional to its weight.
    After the last tile each slot holds draw i with probability w_i / sum w.  Returns
    (take: bool array of the k slots, idx: tile indices of the slots that take, or None).
    The uniforms come from ``rng``, a NumPy generator of its own, so the row's draws are untouched.
    """
    s_tile = float(xp.sum(wc))
    if not s_tile > 0.0:
        return np.zeros(k, dtype=bool), None
    take = rng.random(k) < s_tile / (s_old + s_tile)
    n_take = int(take.sum())
    if n_take == 0:
        return take, None
    cdf = xp.cumsum(wc)
    u = xp.asarray(rng.random(n_take) * float(cdf[-1]))
    idx = xp.minimum(xp.searchsorted(cdf, u, side="right"), len(wc) - 1)
    return take, idx


def draw_time(tvals, kappa, rho, distmarg, rng: np.random.Generator):
    """Draw geocenter time from p(t) ∝ exp(lnI(kappa(t), rho)), one per row of ``kappa``, and return
    (t, kappa(t)).  ``tvals`` is the row integral's time grid (spacing 1/srate), ``kappa`` (k, n_time)
    the data term at the reference distance on it, ``rho`` (k,) the time-independent self-term, and
    ``distmarg(kappa, rho)`` the distance-marginalized ln L (NumPy arrays of one shape).

    At a fixed sky position the time peak has width 1/(2 pi f rho), about 0.03 to 0.1 ms, while the grid
    spacing is 0.5 to 1 ms.  A spline of ln L(t) through the grid cannot represent such a peak, and draws
    from it cluster at the knots.  kappa(t) is band-limited below Nyquist, so its samples fix it between
    the knots: each row is reconstructed by the reflected zero-padded FFT of
    RIFT.likelihood.time_marginalization_quadrature on a grid fine enough for its peak width
    (``required_upsample_factors``, re-checked on the fine grid as ILE's band-limited quadrature does),
    and t is drawn with the density linear between fine knots.  kappa at the drawn t is the same
    band-limited interpolant, evaluated there exactly."""
    from RIFT.likelihood import time_marginalization_quadrature as tmq

    tvals = np.asarray(tvals, dtype=float)
    kappa = np.atleast_2d(np.asarray(kappa, dtype=float))
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    dt = float(tvals[1] - tvals[0])
    lnl = np.asarray(distmarg(kappa, np.broadcast_to(rho[:, None], kappa.shape)), dtype=float)
    sigma, _, meas = tmq.peak_width_from_lnL(lnl, dt)
    factors = tmq.required_upsample_factors(np.where(meas, sigma, np.inf), dt)
    t_out, k_out = np.empty(len(kappa)), np.empty(len(kappa))
    for j in range(len(kappa)):
        f = int(factors[j])
        while True:
            if f > tmq.UPSAMPLE_FACTOR_MAX:
                raise RuntimeError(f"time draw needs an upsampling factor above {tmq.UPSAMPLE_FACTOR_MAX} (fail-closed)")
            k_up = np.real(tmq.reflected_bandlimited_upsample(kappa[j:j + 1], f)) if f > 1 else kappa[j:j + 1]
            l_up = np.asarray(distmarg(k_up, np.full(k_up.shape, rho[j])), dtype=float)
            s_up, _, m_up = tmq.peak_width_from_lnL(l_up, dt / f)
            if int(tmq.required_upsample_factors(np.where(m_up, s_up, np.inf), dt / f)[0]) <= 1:
                break
            f *= 2
        t, _ = tmq.draw_piecewise_linear_log_posterior(l_up, dt / f, t0=float(tvals[0]), uniforms=rng.random((1, 2)))
        t_out[j] = float(t[0])
        k_out[j] = _reflected_bandlimited_value(kappa[j], (t_out[j] - float(tvals[0])) / dt)
    return t_out, k_out


def _reflected_bandlimited_value(x, u: float) -> float:
    """The interpolant of tmq.reflected_bandlimited_upsample at fractional sample index ``u`` of the
    real row ``x``: the trigonometric series of the 2n-periodic even reflection, the Nyquist bin
    split evenly between +/- as in tmq.bandlimited_upsample.  Exact at every sample."""
    x = np.asarray(x, dtype=float)
    r = np.concatenate([x, x[::-1]])
    m = len(r)
    c = np.fft.fft(r) / m
    k = np.fft.fftfreq(m, d=1.0 / m)
    ph = np.exp(2j * np.pi * k * float(u) / m)
    val = c * ph
    nyq = (m % 2 == 0)
    if nyq:            # bin m/2: 0.5 c (e^{i pi u} + e^{-i pi u})
        val[m // 2] = c[m // 2] * np.cos(np.pi * float(u))
    return float(np.real(np.sum(val)))


def distance_log_density(d_prior: str, d_min: float, d_max: float):
    """ln of the normalized distance prior the lookup table was built with (util_InitMargTable).
    Only its default, Euclidean (3 D^2 / (dmax^3 - dmin^3)), is supported; others fail closed."""
    if str(d_prior) not in ("Euclidean", "dL^2"):
        raise ValueError(f"extrinsic draws support the Euclidean distance prior only, got --d-prior {d_prior!r} (fail-closed)")
    lnorm = math.log(3.0) - math.log(d_max ** 3 - d_min ** 3)
    return lambda d: lnorm + 2.0 * np.log(d)


def draw_distance(kappa, rho, d_min: float, d_max: float, d_ref: float, ln_prior, rng: np.random.Generator):
    """Draw D in [d_min, d_max] from p(D) ∝ prior(D) exp(kappa x - rho x^2 / 2), x = d_ref / D, one
    per entry of ``kappa`` and ``rho`` (NumPy arrays).  The density is tabulated on a grid
    uniform in ln D; a cell is chosen by its trapezoid mass and the draw is exact for the density linear in the cell.
    Returns (D, lnI): lnI = ln of the integral of prior(D) exp(...) dD on the grid, which equals
    the lookup table's distance-marginalized ln L when the prior and range match it.  The grid is
    restricted to the span within 45 nats of the peak and refined until ln of the density changes
    by at most 0.02 between nodes within 20 nats of it, so lnI is good to about 1e-4 nat."""
    kappa = np.atleast_1d(np.asarray(kappa, dtype=float))
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    u_lo, u_hi = math.log(d_min), math.log(d_max)
    x_lo, x_hi = d_ref / d_max, d_ref / d_min
    out_d, out_lni = np.empty(len(kappa)), np.empty(len(kappa))
    for j, (ka, rh) in enumerate(zip(kappa, rho)):

        def ln_density(u):                                      # ln of the density in u = ln D
            x = d_ref * np.exp(-u)
            return ln_prior(np.exp(u)) + u + ka * x - 0.5 * rh * x * x

        # Coarse pass over the whole range, fine enough to see the peak (width ~ 1/SNR in u),
        # then a fine grid on the span within 45 nats of the peak, refined until ln of the density
        # changes by at most 0.02 between nodes within 20 nats of it.
        x0 = ka / rh if rh > 0.0 else x_lo
        snr = math.sqrt(max(rh, 0.0)) * min(max(abs(x0), x_lo), x_hi)
        n = int(min(max(4001, 8.0 * max(snr, 1.0) * (u_hi - u_lo) + 1), N_GRID_MAX))
        u = np.linspace(u_lo, u_hi, n)
        lp = ln_density(u)
        keep = np.flatnonzero(lp > float(np.max(lp)) - 45.0)
        a, b = u[max(keep[0] - 1, 0)], u[min(keep[-1] + 1, n - 1)]
        n = 2001
        while True:
            u = np.linspace(a, b, n)
            lp = ln_density(u)
            top = float(np.max(lp))
            step = np.abs(np.diff(lp))[np.maximum(lp[:-1], lp[1:]) > top - 20.0]
            if n >= N_GRID_MAX or float(np.max(step)) <= 0.02:
                break
            n = min(4 * n - 3, N_GRID_MAX)
        f = np.exp(lp - top)
        h = u[1] - u[0]
        cell = 0.5 * h * (f[:-1] + f[1:])
        tot = float(np.sum(cell))
        out_lni[j] = top + math.log(tot)
        c = int(np.searchsorted(np.cumsum(cell), rng.random() * tot, side="right"))
        c = min(c, n - 2)
        fa, fb = f[c], f[c + 1]
        r = rng.random()
        # density linear in the cell, fa at its left end and fb at its right: invert its CDF
        if abs(fb - fa) <= 1e-12 * max(fa, fb):
            frac = r
        else:
            frac = (math.sqrt(fa * fa + (fb * fb - fa * fa) * r) - fa) / (fb - fa)
        out_d[j] = math.exp(u[c] + frac * h)
    return out_d, out_lni


def read_sidecars(ledger_dir: str, version: int) -> dict:
    """Sidecar lines of a version by key (v, s, i), the first in file-name order, as the ledger
    keeps the first row of a key.  A file may end in a partial line (its engine was killed)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(ledger_dir, SIDECAR_PREFIX + "v%02d-*.jsonl" % int(version)))):
        lines = open(f).read().split("\n")
        for n, line in enumerate(lines):
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                if n != len(lines) - 1:
                    raise SystemExit("bad line %d in %s" % (n + 1, f))
                continue
            out.setdefault((r["v"], r["s"], r["i"]), r)
    return out


def joint_draws(ln_w, n_draws, n_out: int, rng: np.random.Generator):
    """Equal-weight joint samples: (row position, draw number) pairs.  Each sample picks a row with
    probability proportional to exp(ln_w) and one of that row's ``n_draws[row]`` draws at random;
    a row picked more often than it has draws repeats them in a shuffled cycle."""
    ln_w = np.asarray(ln_w, dtype=float)
    w = np.exp(ln_w - ln_w.max())
    rows = rng.choice(len(w), size=int(n_out), p=w / w.sum())
    used: dict = {}
    draws = np.empty(len(rows), dtype=int)
    for j, r in enumerate(rows):
        seq = used.get(r)
        if not seq:
            seq = list(rng.permutation(int(n_draws[r])))
            used[r] = seq
        draws[j] = seq.pop()
    return rows, draws


def posterior_table(rows_grid, recs, ln_w, n_out: int, rng: np.random.Generator, event_time: float, n_eff: float):
    """The extrinsic posterior file's text: header POSTERIOR_HEADER, one line per joint sample.
    ``rows_grid`` are the frozen round's OK rows (m1 m2 a1x .. a2z), ``recs`` their sidecar lines,
    ``ln_w`` their weights.  Redshift and source-frame masses use Planck15, as the production
    converter does; p and ps are 0, as in the production extrinsic file (its XML carries neither)."""
    from RIFT import lalsimutils
    from astropy.cosmology import Planck15
    import astropy.units as u
    from scipy import interpolate

    zv = np.arange(0, 20, 0.0025)
    dv = Planck15.luminosity_distance(zv).to(u.Mpc).value
    z_of_d = interpolate.interp1d(dv, zv)
    n_draws = [len(r["ra"]) for r in recs]
    pick, which = joint_draws(ln_w, n_draws, n_out, rng)
    has_tides = len(rows_grid) > 0 and len(rows_grid[0]) >= 10
    header = POSTERIOR_HEADER + (" lambda1 lambda2 lambda_tilde delta_lambda_tilde" if has_tides else "")
    lines = ["# " + header]
    if has_tides:
        from .space import tidal_lambda_tilde
    for r, j in zip(pick, which):
        g, rec = rows_grid[r], recs[r]
        m1, m2 = float(g[0]), float(g[1])
        mtot, eta = m1 + m2, m1 * m2 / (m1 + m2) ** 2
        mc = mtot * eta ** 0.6
        P = lalsimutils.ChooseWaveformParams()
        P.m1, P.m2 = m1, m2
        P.s1x, P.s1y, P.s1z, P.s2x, P.s2y, P.s2z = (float(x) for x in g[2:8])
        dist = float(rec["dist"][j])
        z = float(z_of_d(dist))
        vals = [m1, m2] + [float(x) for x in g[2:8]] + [
            mc, eta, float(rec["ra"][j]), float(rec["dec"][j]), event_time + float(rec["tgeo"][j]),
            float(rec["phiorb"][j]), float(rec["incl"][j]), float(rec["psi"][j]), dist, n_out,
            float(rec["lnL_draw"][j]), 0.0, 0.0, float(n_eff), mtot, m2 / m1,
            float(P.extract_param("xi")), float(P.extract_param("chi_p")),
            m1 / (1 + z), m2 / (1 + z), mc / (1 + z), mtot / (1 + z), z]
        if has_tides:
            l1, l2 = float(g[8]), float(g[9])
            lt, dlt = tidal_lambda_tilde(m1, m2, l1, l2)
            vals += [l1, l2, float(lt), float(dlt)]
        lines.append(" ".join(repr(float(v)) for v in vals))
    return "\n".join(lines) + "\n", pick, which
