"""Prior, coordinates and reported parameters of a ledger run.

One configuration is supported: a quasi-circular precessing binary whose prior is
uniform in (m1, m2) inside a chirp-mass and symmetric-mass-ratio box, with each spin
uniform in magnitude on [0, chi_max] and isotropic.  This is the prior of the last
line of a pseudo_pipe `args_cip_list.txt` built with `--assume-precessing`.

An intrinsic point is 8 numbers in two blocks:

    block A   mc, delta = (m1 - m2)/(m1 + m2), s1z, s2z
    block B   s1p, phi1, s2p, phi2      (in-plane spin magnitude and azimuth)

In these coordinates the prior factorises:

    p(mc, delta)  = mc (1 - delta^2)^(-6/5) / norm
    p(sz)         = ln(chi_max / |sz|) / (2 chi_max)
    p(sp | sz)    = sp / (sz^2 + sp^2) / ln(chi_max / |sz|)
    p(phi)        = 1 / (2 pi)

A proposal acts on block A only.  Block B is drawn from the prior conditional on block
A, so its factors cancel in a weight.  Grid rows are `m1 m2 a1x a1y a1z a2x a2y a2z`,
masses in solar masses, as in a hyperpipeline grid.
"""
import numpy as np
from scipy import integrate

GRID_COLUMNS = ("m1", "m2", "a1x", "a1y", "a1z", "a2x", "a2y", "a2z")
TIDAL_COLUMNS = ("lambda1", "lambda2")
TIDAL_GRID_COLUMNS = GRID_COLUMNS + TIDAL_COLUMNS
PARAMS = ("mc", "q", "chi_eff", "chi_p")
TIDAL_PARAMS = ("lambda_tilde", "delta_lambda_tilde")
A_DIM = 4
REFLECT = np.array([1.0, -1.0, 1.0, 1.0])     # the fold in delta


def _validate_tidal_range(name, rng):
    if len(rng) != 2:
        raise ValueError("bad %s range %r (expected [low, high])" % (name, rng))
    lo, hi = float(rng[0]), float(rng[1])
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi):
        raise ValueError("bad %s range %r" % (name, rng))
    return (lo, hi)


class Box:
    """The prior box.  All densities are functions of block A."""

    def __init__(self, mc_range, eta_range, chi_max, lambda1_range=None, lambda2_range=None):
        self.mc_range = (float(mc_range[0]), float(mc_range[1]))
        self.eta_range = (float(eta_range[0]), float(eta_range[1]))
        self.chi_max = float(chi_max)
        if not (0 < self.mc_range[0] < self.mc_range[1]):
            raise ValueError("bad chirp-mass range %r" % (self.mc_range,))
        if not (0 < self.eta_range[0] < self.eta_range[1] <= 0.25):
            raise ValueError("bad eta range %r" % (self.eta_range,))
        if not (0 < self.chi_max <= 1):
            raise ValueError("bad chi_max %r" % (self.chi_max,))
        self.has_tides = lambda1_range is not None or lambda2_range is not None
        if self.has_tides:
            self.lambda1_range = _validate_tidal_range("lambda1", (0.0, 0.0) if lambda1_range is None else lambda1_range)
            self.lambda2_range = _validate_tidal_range("lambda2", (0.0, 0.0) if lambda2_range is None else lambda2_range)
            self.grid_columns = TIDAL_GRID_COLUMNS
            self.b_uniforms = 6
        else:
            self.lambda1_range = None
            self.lambda2_range = None
            self.grid_columns = GRID_COLUMNS
            self.b_uniforms = 4
        # pseudo_pipe ends the eta range just below 0.25, so delta starts just above zero
        self.delta_min = float(np.sqrt(max(0.0, 1.0 - 4.0 * self.eta_range[1])))
        self.delta_max = float(np.sqrt(1.0 - 4.0 * self.eta_range[0]))
        self._delta_norm = integrate.quad(lambda x: (1.0 - x * x) ** -1.2, self.delta_min, self.delta_max)[0]
        self._mc_norm = 0.5 * (self.mc_range[1] ** 2 - self.mc_range[0] ** 2)
        grid = np.linspace(self.delta_min, self.delta_max, 200001)
        dens = (1.0 - grid ** 2) ** -1.2
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(grid) * (dens[1:] + dens[:-1]))])
        self._delta_grid, self._delta_cdf = grid, cdf / cdf[-1]

    def to_json(self):
        out = dict(mc_range=list(self.mc_range), eta_range=list(self.eta_range), chi_max=self.chi_max)
        if self.has_tides:
            out["lambda1_range"] = list(self.lambda1_range)
            out["lambda2_range"] = list(self.lambda2_range)
        return out

    @classmethod
    def from_json(cls, d):
        return cls(d["mc_range"], d["eta_range"], d["chi_max"],
                   lambda1_range=d.get("lambda1_range"), lambda2_range=d.get("lambda2_range"))

    def ln_prior_A(self, a):
        """ln p(mc, delta, s1z, s2z); -inf outside the support."""
        a = np.atleast_2d(np.asarray(a, dtype=float))
        mc, d, s1z, s2z = a.T
        ok = ((mc > self.mc_range[0]) & (mc < self.mc_range[1]) & (d >= self.delta_min) & (d < self.delta_max)
              & (np.abs(s1z) < self.chi_max) & (np.abs(s2z) < self.chi_max) & (s1z != 0) & (s2z != 0))
        out = np.full(len(a), -np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (np.log(mc / self._mc_norm) - 1.2 * np.log1p(-d * d) - np.log(self._delta_norm)
                   + np.log(np.log(self.chi_max / np.abs(s1z)) / (2 * self.chi_max))
                   + np.log(np.log(self.chi_max / np.abs(s2z)) / (2 * self.chi_max)))
        out[ok] = val[ok]
        return out

    def prior_A(self, u):
        """Block A from the prior.  u: 6 uniforms."""
        lo, hi = self.mc_range
        return np.array([np.sqrt(lo * lo + u[0] * (hi * hi - lo * lo)),
                         np.interp(u[1], self._delta_cdf, self._delta_grid),
                         self.chi_max * u[2] * (2 * u[3] - 1), self.chi_max * u[4] * (2 * u[5] - 1)])

    def draw_B(self, a, u):
        """Block B from the prior conditional on block A.  u: (n, 4) or (n, 6) uniforms."""
        a, u = np.atleast_2d(a), np.atleast_2d(u)
        out = np.empty((len(a), self.b_uniforms))
        for j, col in ((0, 2), (2, 3)):
            sz = np.abs(a[:, col])
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                out[:, j] = sz * np.sqrt(np.expm1(2.0 * u[:, j] * np.log(self.chi_max / sz)))
            out[:, j + 1] = 2 * np.pi * u[:, j + 1]
        if self.has_tides:
            lo1, hi1 = self.lambda1_range
            lo2, hi2 = self.lambda2_range
            out[:, 4] = lo1 + u[:, 4] * (hi1 - lo1)
            out[:, 5] = lo2 + u[:, 5] * (hi2 - lo2)
        return out


def to_grid(a, b):
    """Grid rows from blocks A and B."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    mc, d, s1z, s2z = a.T
    eta = 0.25 * (1.0 - d * d)
    mtot = mc * eta ** -0.6
    cols = [0.5 * mtot * (1 + d), 0.5 * mtot * (1 - d),
            b[:, 0] * np.cos(b[:, 1]), b[:, 0] * np.sin(b[:, 1]), s1z,
            b[:, 2] * np.cos(b[:, 3]), b[:, 2] * np.sin(b[:, 3]), s2z]
    if b.shape[1] >= 6:
        cols += [b[:, 4], b[:, 5]]
    return np.column_stack(cols)


def from_grid(g):
    """Blocks A and B from grid rows."""
    g = np.atleast_2d(g)
    m1, m2 = g[:, 0], g[:, 1]
    a = np.column_stack([(m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, (m1 - m2) / (m1 + m2), g[:, 4], g[:, 7]])
    b_cols = [np.hypot(g[:, 2], g[:, 3]), np.arctan2(g[:, 3], g[:, 2]) % (2 * np.pi),
              np.hypot(g[:, 5], g[:, 6]), np.arctan2(g[:, 6], g[:, 5]) % (2 * np.pi)]
    if g.shape[1] >= 10:
        b_cols += [g[:, 8], g[:, 9]]
    return a, np.column_stack(b_cols)


def tidal_lambda_tilde(m1, m2, l1, l2):
    """Effective tidal deformability (lambda_tilde, delta_lambda_tilde) per Lackey et al. 1402.5156."""
    mt = m1 + m2
    eta = m1 * m2 / (mt * mt)
    q = np.sqrt(np.maximum(0.0, 1.0 - 4.0 * eta)) * np.sign(m1 - m2)
    ls, la = l1 + l2, l1 - l2
    lam_til = (8.0 / 13.0) * ((1.0 + 7.0 * eta - 31.0 * eta * eta) * ls
                              + q * (1.0 + 9.0 * eta - 11.0 * eta * eta) * la)
    dlam_til = 0.5 * (q * (1.0 - 13272.0 * eta / 1319.0 + 8944.0 * eta * eta / 1319.0) * ls
                      + (1.0 - 15910.0 * eta / 1319.0 + 32850.0 * eta * eta / 1319.0
                         + 3380.0 * eta ** 3 / 1319.0) * la)
    return lam_til, dlam_til


def summaries(g):
    """Reported parameters from grid rows."""
    g = np.atleast_2d(g)
    m1, m2 = g[:, 0], g[:, 1]
    q = m2 / m1
    c1p, c2p = np.hypot(g[:, 2], g[:, 3]), np.hypot(g[:, 5], g[:, 6])
    out = dict(mc=(m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, q=q,
               chi_eff=(m1 * g[:, 4] + m2 * g[:, 7]) / (m1 + m2),
               chi_p=np.maximum(c1p, (4 * q + 3) / (4 + 3 * q) * q * c2p))
    if g.shape[1] >= 10:
        lt, dlt = tidal_lambda_tilde(m1, m2, g[:, 8], g[:, 9])
        out["lambda_tilde"] = lt
        out["delta_lambda_tilde"] = dlt
    return out
