"""Block A in the PN-phase coordinates mu1, mu2 (RIFT.misc.tools, Morisaki's), for low-mass binaries.

At low mass the posterior of (mc, delta, s1z, s2z) bends along the mc-q-chi_eff degeneracy, and a
few Gaussians miss its tail (GWTC-3 ledger campaign: k-hat 0.72 to 0.91 in the frozen round).  mu1
and mu2 are the leading principal combinations of the 0PN, 1PN and 1.5PN phase coefficients, in which
that degeneracy is close to linear.  A proposal with block_a_coords "mu" fits and draws in

    u = (mu1, delta, mu2, s2z)

delta kept second so the fold delta -> -delta (space.REFLECT) applies unchanged.  At fixed delta and
s2z the map (mc, s1z) -> (mu1, mu2) is one to one: mu1 and mu2 are linear in psi0, psi2, psi3,
which scale as mc^(-5/3), mc^(-1) and mc^(-2/3), and only psi3 depends on s1z, linearly.  So

    q_A(a) = q_u(u(a)) |d(mu1, mu2) / d(mc, s1z)|

with the determinant in closed form (ln_jacobian).  Weighted rows in A are weighted rows in u, so a
fit needs no Jacobian.
"""
import numpy as np

from RIFT.misc import tools


def _q_eta(delta):
    q = (1.0 - delta) / (1.0 + delta)
    return q, q / (1.0 + q) ** 2


def to_u(a):
    """Rows (mc, delta, s1z, s2z), delta >= 0, to rows (mu1, delta, mu2, s2z)."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    mc, d, s1z, s2z = a.T
    q, _ = _q_eta(d)
    mu1, mu2, _ = tools.Mcqchi1chi2Tomu1mu2mu3(mc, q, s1z, s2z)
    return np.column_stack([mu1, d, mu2, s2z])


def _mc_of(target, eta):
    """The mc at which tools._cancel_psi3, positive and decreasing from inf to 0, equals target > 0.
    tools.mu1mu2etaToMc starts from mu1^(-3/5), which fails for mu1 <= 0: a region with a
    preimage, a fifth of the prior at mc 20 to 30."""
    lo = hi = 1.0
    for _ in range(400):
        if tools._cancel_psi3(hi, eta) < target:
            break
        lo, hi = hi, 2.0 * hi
    for _ in range(400):
        if tools._cancel_psi3(lo, eta) >= target:
            break
        lo, hi = 0.5 * lo, lo
    if not tools._cancel_psi3(lo, eta) >= target > tools._cancel_psi3(hi, eta):
        return np.nan
    while hi / lo - 1.0 > 1e-13:
        mid = np.sqrt(lo * hi)
        if not lo < mid < hi:
            break
        lo, hi = (mid, hi) if tools._cancel_psi3(mid, eta) >= target else (lo, mid)
    return np.sqrt(lo * hi)


def from_u(u):
    """One row (mu1, delta, mu2, s2z) to (mc, delta, s1z, s2z); nan where there is no preimage."""
    mu1, d, mu2, s2z = (float(v) for v in u)
    if not (0.0 <= d < 1.0) or not np.isfinite([mu1, mu2, s2z]).all():
        return np.full(4, np.nan)
    q, eta = _q_eta(d)
    target = mu1 - (tools.U[0, 2] / tools.U[1, 2]) * mu2      # psi3 cancelled: a function of mc and eta
    if not target > 0.0:                                     # a far tail draw: no preimage
        return np.full(4, np.nan)
    try:
        mc = float(_mc_of(target, eta))
        s1z = float(tools.mu2Mcetachi2Tochi1(mu2, mc, eta, s2z))
    except (ValueError, OverflowError, ZeroDivisionError, FloatingPointError):
        return np.full(4, np.nan)
    if not (np.isfinite(mc) and np.isfinite(s1z) and mc > 0.0):
        return np.full(4, np.nan)
    return np.array([mc, d, s1z, s2z])


def ln_jacobian(a):
    """ln |d(mu1, mu2) / d(mc, s1z)| at fixed delta and s2z, rows (mc, delta, s1z, s2z)."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    mc, d, s1z, s2z = a.T
    q, eta = _q_eta(d)
    p0 = tools.psi0(mc)
    p2 = tools.psi2(mc, eta)
    p3 = tools.psi3(mc, q, s1z, s2z)
    dbeta_ds1 = (113.0 / 12.0 + 25.0 * q / 4.0) / (1.0 + q) ** 2
    dp3_ds1 = p0 * 4.0 * dbeta_ds1 * eta ** -0.6 * np.pi * mc * tools.MsunToTime * tools.fref
    U = tools.U
    dmc = [U[k, 0] * (-5.0 / 3.0) * p0 / mc + U[k, 1] * (-1.0) * p2 / mc + U[k, 2] * (-2.0 / 3.0) * p3 / mc
           for k in (0, 1)]
    ds1 = [U[k, 2] * dp3_ds1 for k in (0, 1)]
    return np.log(np.abs(dmc[0] * ds1[1] - dmc[1] * ds1[0]))
