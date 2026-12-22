"""Pure-NumPy network-frame coordinates and defensive 2D sky proposal.

This module intentionally uses only NumPy, SciPy, and scikit-learn (ZERO
``cupy`` or ``jax`` imports) so CPU-only tests, ``verify``, and both single-stack
GPU backends share one deterministic sky-proposal representation.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import socket
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

_LOG_4PI = math.log(4.0 * math.pi)
_LOG_2PI = math.log(2.0 * math.pi)
_TAIL_SIGMA = 8.5  # Phi(-8.5) ~ 9.5e-18 << 1e-12

# Pilot settings: engine.json keys, written by bin/rift-run at the first start (defaults
# included) and read by the worker from that record, never from its environment.
#   pilot_draws     sky draws per pilot point and stage.  262144: on GW150914 (one A100, 24
#                   points, SNR ~22, diag2 2026-12-05) pilots of 16384 / 65536 / 262144 draws
#                   gave rows at 65536 draws with empirical sigma 0.57-0.59 / 0.28-0.41 / 0.18.
#   pilot_points    intrinsic points of the first lease used by the pilot.
#   pilot_stages    1: fit to prior draws.  2: refit to draws from the stage-1 mixture,
#                   weighted by likelihood times p/q (run_pilot).  2: on the same data (job
#                   22210668, two seeds) the second stage raised the pilot's Kish n_eff per
#                   point from 2-8 to 21-211 and the rows' median n_eff at 65536 draws from
#                   24 to 39; it adds 12-17 s once per run.
#   pilot_resample  size of the weighted resample the mixture is fitted to.
#   sky_components  components of the 2D Gaussian mixture.
PILOT_DEFAULTS = {"pilot_draws": 262144, "pilot_points": 8, "pilot_stages": 2,
                  "pilot_resample": 25000, "sky_components": 8}
PILOT_STAGES = (1, 2)
_PILOT_MIN = {"pilot_draws": 1024, "pilot_points": 1, "pilot_resample": 1, "sky_components": 1}
# Keys an earlier tree read (with an environment fallback); a record holding one fails closed
# rather than being ignored.
_LEGACY_PILOT_KEYS = {"pilot_samples": "pilot_draws", "pilot_count": "pilot_points"}


def _as_int(name: str, val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer, got {val!r} (fail-closed)")
    try:
        f = float(val)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got {val!r} (fail-closed)") from None
    if not math.isfinite(f) or f != int(f):
        raise ValueError(f"{name} must be an integer, got {val!r} (fail-closed)")
    return int(f)


def pilot_settings(meta: dict[str, Any] | None) -> dict[str, int]:
    """The pilot settings from run metadata (engine.json), defaults filled in, validated."""
    meta = meta or {}
    for old, new in _LEGACY_PILOT_KEYS.items():
        if meta.get(old) is not None:
            raise ValueError(f"run setting {old!r} is no longer read; it is {new!r} now (fail-closed)")
    out = {}
    for key, default in PILOT_DEFAULTS.items():
        out[key] = _as_int(key, meta.get(key) if meta.get(key) is not None else default)
        if key in _PILOT_MIN and out[key] < _PILOT_MIN[key]:
            raise ValueError(f"{key} must be at least {_PILOT_MIN[key]}, got {out[key]} (fail-closed)")
    if out["pilot_stages"] not in PILOT_STAGES:
        raise ValueError(f"pilot_stages must be one of {PILOT_STAGES}, got {out['pilot_stages']} (fail-closed)")
    return out


def run_seed_from_meta(meta: dict[str, Any] | None) -> int:
    """The run seed: ``meta["seed"]`` when given (direct use), else the run's config.json seed,
    which resident.py hands the worker under ``meta["config"]``."""
    meta = meta or {}
    for val in (meta.get("seed"), meta.get("run_seed"), (meta.get("config") or {}).get("seed")):
        if val is not None:
            return _as_int("seed", val)
    return 0


def deterministic_seed(*parts: Any) -> int:
    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest(), "little")


def pilot_draw_seed(run_seed: int, stage: int, idx: int, row) -> int:
    """Seed of one pilot point's draws.  Stage 1 keeps the seed the single-stage pilot used."""
    if int(stage) == 1:
        return deterministic_seed("pilot", int(run_seed), idx, row)
    return deterministic_seed("pilot", int(run_seed), "stage", int(stage), idx, row)


def pilot_fit_seed(run_seed: int, stage: int, rows: list) -> int:
    if int(stage) == 1:
        return deterministic_seed("fit_sky", int(run_seed), rows) % (1 << 32)
    return deterministic_seed("fit_sky", int(run_seed), "stage", int(stage), rows) % (1 << 32)


def build_network_frame(loc1, loc2) -> np.ndarray:
    """Build an orthonormal ECEF->network rotation matrix ``R`` with ``det(R) = +1``.

    The z-axis is aligned with the unit baseline ``(loc2 - loc1) / |loc2 - loc1|``.
    Raises ``ValueError`` when ``|loc2 - loc1| < 1.0`` m.
    """
    p1 = np.asarray(loc1, dtype=np.float64)
    p2 = np.asarray(loc2, dtype=np.float64)
    if p1.shape != (3,) or p2.shape != (3,):
        raise ValueError(f"Expected 3-vectors for detector locations, got {p1.shape} and {p2.shape}")
    baseline = p2 - p1
    norm_b = float(np.linalg.norm(baseline))
    if not np.isfinite(norm_b) or norm_b < 1.0:
        raise ValueError(
            "build_network_frame: degenerate baseline (|loc2-loc1| < 1 m); "
            "a network sky frame requires two distinct detectors."
        )
    zhat = baseline / norm_b
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(zhat[2]) > 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    xhat = ref - zhat * np.dot(ref, zhat)
    xhat = xhat / np.linalg.norm(xhat)
    yhat = np.cross(zhat, xhat)
    return np.stack([xhat, yhat, zhat], axis=0)


def radec_to_ehat(ra, dec, gmst: float) -> np.ndarray:
    """Map equatorial ``(ra, dec)`` to ECEF source unit vector matching ``jax_ile.coordinates``."""
    ra_arr = np.asarray(ra, dtype=np.float64)
    dec_arr = np.asarray(dec, dtype=np.float64)
    cos_dec = np.cos(dec_arr)
    gha = float(gmst) - ra_arr
    return np.stack([cos_dec * np.cos(gha), -cos_dec * np.sin(gha), np.sin(dec_arr)], axis=-1)


def ehat_to_radec(ehat, gmst: float) -> tuple[np.ndarray, np.ndarray]:
    """Map ECEF source unit vector to ``(ra, dec)`` with ``ra in [0, 2*pi)``."""
    vec = np.asarray(ehat, dtype=np.float64)
    ex, ey, ez = vec[..., 0], vec[..., 1], vec[..., 2]
    dec = np.arctan2(ez, np.hypot(ex, ey))
    gha = np.arctan2(-ey, ex)
    ra = np.mod(float(gmst) - gha, 2.0 * np.pi)
    return ra, dec


def equatorial_to_network(ra, dec, R, gmst: float) -> tuple[np.ndarray, np.ndarray]:
    """Map equatorial ``(ra, dec)`` to network angles ``(theta_n, phi_n)``."""
    R_mat = np.asarray(R, dtype=np.float64)
    ehat = radec_to_ehat(ra, dec, gmst)
    v = np.tensordot(ehat, R_mat, axes=([-1], [-1]))
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    theta_n = np.arctan2(np.hypot(vx, vy), vz)
    phi_n = np.mod(np.arctan2(vy, vx), 2.0 * np.pi)
    return theta_n, phi_n


def network_to_equatorial(theta_n, phi_n, R, gmst: float) -> tuple[np.ndarray, np.ndarray]:
    """Map network angles ``(theta_n, phi_n)`` to equatorial ``(ra, dec)``."""
    R_mat = np.asarray(R, dtype=np.float64)
    th = np.asarray(theta_n, dtype=np.float64)
    ph = np.asarray(phi_n, dtype=np.float64)
    sin_t = np.sin(th)
    v = np.stack([sin_t * np.cos(ph), sin_t * np.sin(ph), np.cos(th)], axis=-1)
    ehat = np.tensordot(v, R_mat, axes=([-1], [0]))
    return ehat_to_radec(ehat, gmst)


def reflect_cos(c) -> np.ndarray:
    """Fold the real line onto ``[-1, 1]`` by mirror reflection (period 4)."""
    arr = np.asarray(c, dtype=np.float64)
    x = np.mod(arr + 1.0, 4.0) - 1.0
    return np.where(x > 1.0, 2.0 - x, x)


def _signs_for_images(ms: np.ndarray) -> np.ndarray:
    return np.where((np.abs(ms).astype(np.int64) % 2) == 0, 1.0, -1.0)


def _safe_log_weight(w: float) -> float:
    return -np.inf if w <= 0.0 else math.log(w)


class Defensive2DNetworkSkyProposal:
    """Defensive 3-component mixture proposal in network-frame ``(cos_theta_n, phi_n)``.

    ``q_sky(cos_theta_n, phi_n) = w_prior * (1/(4*pi))
                                + w_ring * p_ring(cos_theta_n)/(2*pi)
                                + w_gmm * p_gmm_reflected(cos_theta_n, phi_n)``

    ``adapt_incl`` is unconditionally ``False``: inclination is never shared across
    intrinsic points for precessing L-frame safety.
    """

    def __init__(
        self,
        R=None,
        gmst: float = 0.0,
        w_prior: float = 0.05,
        w_ring: float = 0.15,
        w_gmm: float = 0.80,
        n_components: int = 8,
        cov_inflate: float = 1.5,
    ) -> None:
        self.R = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64).copy()
        if self.R.shape != (3, 3):
            raise ValueError(f"Expected (3, 3) rotation matrix R, got {self.R.shape}")
        self.gmst = float(gmst)
        self.w_prior = float(w_prior)
        self.w_ring = float(w_ring)
        self.w_gmm = float(w_gmm)
        if min(self.w_prior, self.w_ring, self.w_gmm) < 0.0:
            raise ValueError("Mixture weights must be non-negative")
        total_w = self.w_prior + self.w_ring + self.w_gmm
        if not np.isfinite(total_w) or abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Mixture weights must sum to 1.0, got {total_w}")
        self.w_prior /= total_w
        self.w_ring /= total_w
        self.w_gmm /= total_w
        self.n_components = max(1, int(n_components))
        self.cov_inflate = float(cov_inflate)
        if self.cov_inflate <= 0.0 or not np.isfinite(self.cov_inflate):
            raise ValueError(f"cov_inflate must be finite and positive, got {cov_inflate!r}")

        self.is_fitted: bool = False
        self.phi_shift: float = 0.0
        self.ring_w: np.ndarray | None = None
        self.ring_mu: np.ndarray | None = None
        self.ring_sd: np.ndarray | None = None
        self.gmm_w: np.ndarray | None = None
        self.gmm_mu: np.ndarray | None = None
        self.gmm_covs: np.ndarray | None = None
        self.gmm_chol: np.ndarray | None = None
        self.gmm_inv: np.ndarray | None = None
        self.gmm_lnorm: np.ndarray | None = None
        self.fit_diagnostics: dict[str, Any] | None = None

    @property
    def adapt_incl(self) -> bool:
        """Always False: inclination is never adapted across intrinsic points."""
        return False

    def fit(self, cos_theta, phi, log_weights, seed: int = 0, resample: int = 25000) -> "Defensive2DNetworkSkyProposal":
        """Fit ring (1D) and seam-rotated reflected (2D) GMMs from weighted pilot draws.

        The mixtures are fitted to ``min(resample, max(4000, n_finite))`` draws resampled with
        replacement in proportion to the weights.  ``fit_diagnostics`` records the resample
        size, how many distinct draws it holds, and per 2D component the distinct draws
        assigned to it (GMM ``predict``); a component with one is fitted to copies of one draw."""
        ct_all = np.asarray(cos_theta, dtype=np.float64).ravel()
        ph_all = np.mod(np.asarray(phi, dtype=np.float64).ravel(), 2.0 * np.pi)
        lw_all = np.asarray(log_weights, dtype=np.float64).ravel()
        if not (len(ct_all) == len(ph_all) == len(lw_all)):
            raise ValueError("cos_theta, phi, and log_weights must have equal lengths")
        valid = np.isfinite(lw_all) & np.isfinite(ct_all) & np.isfinite(ph_all)
        if not np.any(valid):
            raise ValueError("Defensive2DNetworkSkyProposal.fit: no finite weighted samples")

        ct_v = np.clip(ct_all[valid], -1.0, 1.0)
        ph_v = ph_all[valid]
        lw_v = lw_all[valid] - logsumexp(lw_all[valid])
        w = np.exp(lw_v)
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            raise ValueError("Defensive2DNetworkSkyProposal.fit: degenerate weight sum")
        w /= w_sum

        rng = np.random.default_rng(int(seed))
        n_res = min(int(resample), max(4000, len(w)))
        idx = rng.choice(len(w), size=n_res, replace=True, p=w)
        ct = ct_v[idx]
        ph = ph_v[idx]

        # Rotate phi_n so the widest empty gap sits at the 0 / 2*pi seam.
        ph_sorted = np.sort(ph)
        gaps = np.diff(np.concatenate([ph_sorted, [ph_sorted[0] + 2.0 * np.pi]]))
        k_gap = int(np.argmax(gaps))
        self.phi_shift = float((ph_sorted[k_gap] + 0.5 * gaps[k_gap]) % (2.0 * np.pi))
        ph_s = np.mod(ph - self.phi_shift, 2.0 * np.pi)

        rs1 = int(seed) % (1 << 32)
        rs2 = (int(seed) + 1) % (1 << 32)

        g1 = GaussianMixture(
            n_components=min(2, len(ct)), covariance_type="full",
            reg_covar=1e-4, random_state=rs1, n_init=3,
        )
        g1.fit(ct[:, None])
        ring_w = np.asarray(g1.weights_, dtype=np.float64)
        self.ring_w = ring_w / np.sum(ring_w)
        self.ring_mu = np.asarray(g1.means_[:, 0], dtype=np.float64)
        self.ring_sd = np.sqrt(
            np.asarray(g1.covariances_[:, 0, 0], dtype=np.float64) * (self.cov_inflate ** 2) + 1e-4
        )

        X = np.column_stack([ct, ph_s])
        g2 = GaussianMixture(
            n_components=min(self.n_components, len(X)), covariance_type="full",
            reg_covar=1e-4, random_state=rs2, n_init=3,
        )
        g2.fit(X)
        gmm_w = np.asarray(g2.weights_, dtype=np.float64)
        self.gmm_w = gmm_w / np.sum(gmm_w)
        self.gmm_mu = np.asarray(g2.means_, dtype=np.float64)
        covs = np.asarray(g2.covariances_, dtype=np.float64) * (self.cov_inflate ** 2)
        covs[:, 0, 0] += 1e-4
        covs[:, 1, 1] += 1e-4
        self._set_gmm_covs(covs)
        labels = g2.predict(X)
        per_comp = [int(len(np.unique(idx[labels == k]))) for k in range(len(self.gmm_w))]
        self.fit_diagnostics = {
            "n_draws": int(len(ct_all)),
            "n_finite": int(np.sum(valid)),
            "resample_size": int(n_res),
            "distinct_resampled_draws": int(len(np.unique(idx))),
            "component_distinct_draws": per_comp,
            "components_on_one_draw": int(sum(1 for c in per_comp if c <= 1)),
        }
        self.is_fitted = True
        return self

    def _set_gmm_covs(self, covs: np.ndarray) -> None:
        covs = np.asarray(covs, dtype=np.float64)
        self.gmm_covs = covs
        self.gmm_chol = np.linalg.cholesky(covs)
        self.gmm_inv = np.linalg.inv(covs)
        signs, logdets = np.linalg.slogdet(covs)
        if not np.all(signs > 0):
            raise ValueError("2D GMM covariance matrices must be positive definite")
        self.gmm_lnorm = -_LOG_2PI - 0.5 * logdets

    def image_offsets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return exact reflection/periodic image integer grids ``(m_ring, s_ring, m_gmm, s_gmm, j_gmm)``.

        Defaults are ``m in (-2,-1,0,1,2)`` for the 1D ring and ``m in (-1,0,1) x j in (-1,0,1)``
        for the 2D GMM, automatically extending whenever ``max(std) > 0.35`` so boundary tail < 1e-12.
        """
        if not self.is_fitted:
            m_r = np.arange(-2, 3, dtype=np.float64)
            m_g = np.arange(-1, 2, dtype=np.float64)
            j_g = np.arange(-1, 2, dtype=np.float64)
            return m_r, _signs_for_images(m_r), m_g, _signs_for_images(m_g), j_g

        max_sd_ring = float(np.max(self.ring_sd))
        if max_sd_ring > 0.35:
            max_abs_mu_r = float(np.max(np.abs(self.ring_mu)))
            M_ring = max(2, int(math.ceil((1.0 + max_abs_mu_r + _TAIL_SIGMA * max_sd_ring) / 2.0)))
        else:
            M_ring = 2

        sd_g_c = np.sqrt(np.maximum(self.gmm_covs[:, 0, 0], 0.0))
        sd_g_p = np.sqrt(np.maximum(self.gmm_covs[:, 1, 1], 0.0))
        max_sd_c = float(np.max(sd_g_c))
        max_sd_p = float(np.max(sd_g_p))
        if max_sd_c > 0.35:
            max_abs_mu_c = float(np.max(np.abs(self.gmm_mu[:, 0])))
            M_gmm = max(1, int(math.ceil((1.0 + max_abs_mu_c + _TAIL_SIGMA * max_sd_c) / 2.0)))
        else:
            M_gmm = 1

        if max_sd_p > 0.35:
            extra_p = max(
                0.0,
                float(np.max(-self.gmm_mu[:, 1])),
                float(np.max(self.gmm_mu[:, 1] - 2.0 * np.pi)),
            )
            J_gmm = max(1, int(math.ceil((extra_p + _TAIL_SIGMA * max_sd_p) / (2.0 * np.pi))))
        else:
            J_gmm = 1

        m_r = np.arange(-M_ring, M_ring + 1, dtype=np.float64)
        m_g = np.arange(-M_gmm, M_gmm + 1, dtype=np.float64)
        j_g = np.arange(-J_gmm, J_gmm + 1, dtype=np.float64)
        return m_r, _signs_for_images(m_r), m_g, _signs_for_images(m_g), j_g

    def _log_q_chunk(self, ct: np.ndarray, ph_n: np.ndarray, offsets) -> np.ndarray:
        m_r, s_r, m_g, s_g, j_g = offsets
        log_rw = np.log(np.maximum(self.ring_w, 1e-300))
        log_gw = np.log(np.maximum(self.gmm_w, 1e-300))
        ph_s = np.mod(ph_n - self.phi_shift, 2.0 * np.pi)

        # Ring density on cos_theta_n, uniform in phi_n -> divide by 2*pi.
        c_img = s_r[None, :, None] * ct[None, None, :] + 2.0 * m_r[None, :, None]
        z_r = (c_img - self.ring_mu[:, None, None]) / self.ring_sd[:, None, None]
        lp_r_img = -0.5 * _LOG_2PI - np.log(self.ring_sd[:, None, None]) - 0.5 * z_r * z_r
        lp_r = logsumexp(log_rw[:, None] + logsumexp(lp_r_img, axis=1), axis=0) - _LOG_2PI

        # 2D reflected+periodic GMM density in (cos_theta_n, ph_s).
        cg = s_g[None, :, None, None] * ct[None, None, None, :] + 2.0 * m_g[None, :, None, None]
        dc = cg - self.gmm_mu[:, 0, None, None, None]
        dp = (ph_s[None, None, None, :] + 2.0 * np.pi * j_g[None, None, :, None]) - self.gmm_mu[:, 1, None, None, None]
        inv00 = self.gmm_inv[:, 0, 0, None, None, None]
        inv01 = self.gmm_inv[:, 0, 1, None, None, None]
        inv11 = self.gmm_inv[:, 1, 1, None, None, None]
        qf = inv00 * dc * dc + 2.0 * inv01 * dc * dp + inv11 * dp * dp
        lp_g_img = self.gmm_lnorm[:, None, None, None] - 0.5 * qf
        lp_g = logsumexp(log_gw[:, None] + logsumexp(lp_g_img, axis=(1, 2)), axis=0)

        lp_p = np.full(ct.shape, -_LOG_4PI, dtype=np.float64)
        terms = np.stack([
            _safe_log_weight(self.w_prior) + lp_p,
            _safe_log_weight(self.w_ring) + lp_r,
            _safe_log_weight(self.w_gmm) + lp_g,
        ], axis=0)
        return logsumexp(terms, axis=0)

    def log_q(self, cos_theta, phi):
        """Evaluate ``log q_sky(cos_theta_n, phi_n)`` on scalar or arbitrary array shapes."""
        ct_b, ph_b = np.broadcast_arrays(
            np.asarray(cos_theta, dtype=np.float64),
            np.asarray(phi, dtype=np.float64),
        )
        orig_ndim = ct_b.ndim
        orig_shape = ct_b.shape
        ct_flat = np.clip(ct_b.ravel(), -1.0, 1.0)
        ph_flat = np.mod(ph_b.ravel(), 2.0 * np.pi)
        if not self.is_fitted:
            out = np.full(ct_flat.shape, -_LOG_4PI, dtype=np.float64)
        else:
            offsets = self.image_offsets()
            chunk = 8192
            n = len(ct_flat)
            if n <= chunk:
                out = self._log_q_chunk(ct_flat, ph_flat, offsets)
            else:
                out = np.empty(n, dtype=np.float64)
                for s0 in range(0, n, chunk):
                    s1 = min(s0 + chunk, n)
                    out[s0:s1] = self._log_q_chunk(ct_flat[s0:s1], ph_flat[s0:s1], offsets)
        out = out.reshape(orig_shape)
        return float(out) if orig_ndim == 0 else out

    def sample_network(self, n: int, rng=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw ``n`` samples in network coordinates ``(cos_theta_n, phi_n, log_w_sky)``."""
        n = int(n)
        if n < 0:
            raise ValueError(f"Sample count must be non-negative, got {n}")
        if n == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return empty, empty, empty
        if rng is None:
            gen = np.random.default_rng()
        elif isinstance(rng, (int, np.integer)):
            gen = np.random.default_rng(int(rng))
        else:
            gen = rng

        if not self.is_fitted:
            ct = gen.uniform(-1.0, 1.0, n)
            ph_n = gen.uniform(0.0, 2.0 * np.pi, n)
            log_w_sky = np.zeros(n, dtype=np.float64)
            return ct, ph_n, log_w_sky

        u = gen.random(n)
        n_p = int(np.sum(u < self.w_prior))
        n_r = int(np.sum((u >= self.w_prior) & (u < self.w_prior + self.w_ring)))
        n_g = n - n_p - n_r

        ct_parts, ph_parts = [], []
        if n_p > 0:
            ct_parts.append(gen.uniform(-1.0, 1.0, n_p))
            ph_parts.append(gen.uniform(0.0, 2.0 * np.pi, n_p))
        if n_r > 0:
            rc = gen.choice(len(self.ring_w), size=n_r, p=self.ring_w)
            raw_r = self.ring_mu[rc] + self.ring_sd[rc] * gen.standard_normal(n_r)
            ct_parts.append(reflect_cos(raw_r))
            ph_parts.append(gen.uniform(0.0, 2.0 * np.pi, n_r))
        if n_g > 0:
            gc = gen.choice(len(self.gmm_w), size=n_g, p=self.gmm_w)
            z2 = gen.standard_normal((n_g, 2))
            raw_g = self.gmm_mu[gc] + np.einsum("nij,nj->ni", self.gmm_chol[gc], z2)
            ct_parts.append(reflect_cos(raw_g[:, 0]))
            ph_parts.append(np.mod(raw_g[:, 1] + self.phi_shift, 2.0 * np.pi))

        ct = np.concatenate(ct_parts) if len(ct_parts) > 1 else ct_parts[0]
        ph_n = np.concatenate(ph_parts) if len(ph_parts) > 1 else ph_parts[0]
        perm = gen.permutation(n)
        ct = np.asarray(ct[perm], dtype=np.float64)
        ph_n = np.asarray(ph_n[perm], dtype=np.float64)
        log_w_sky = -_LOG_4PI - self.log_q(ct, ph_n)
        return ct, ph_n, log_w_sky

    def sample(self, n: int, rng=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw ``n`` sky positions returning ``(ra, dec, log_w_sky)`` where ``log_w_sky = -log(4*pi) - log_q``."""
        ct, ph_n, log_w_sky = self.sample_network(n, rng=rng)
        if len(ct) == 0:
            return ct, ph_n, log_w_sky
        theta_n = np.arccos(np.clip(ct, -1.0, 1.0))
        ra, dec = network_to_equatorial(theta_n, ph_n, self.R, self.gmst)
        return np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64), log_w_sky

    def to_dict(self) -> dict[str, Any]:
        """Serialize proposal state to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "version": 1,
            "adapt_incl": False,
            "R": self.R.tolist(),
            "gmst": float(self.gmst),
            "w_prior": float(self.w_prior),
            "w_ring": float(self.w_ring),
            "w_gmm": float(self.w_gmm),
            "n_components": int(self.n_components),
            "cov_inflate": float(self.cov_inflate),
            "fitted": bool(self.is_fitted),
        }
        if self.is_fitted:
            out.update({
                "phi_shift": float(self.phi_shift),
                "ring_w": self.ring_w.tolist(),
                "ring_mu": self.ring_mu.tolist(),
                "ring_sd": self.ring_sd.tolist(),
                "gmm_w": self.gmm_w.tolist(),
                "gmm_mu": self.gmm_mu.tolist(),
                "gmm_covs": self.gmm_covs.tolist(),
                "gmm_chol": self.gmm_chol.tolist(),
                "gmm_inv": self.gmm_inv.tolist(),
                "gmm_lnorm": self.gmm_lnorm.tolist(),
            })
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Defensive2DNetworkSkyProposal":
        """Reconstruct a proposal from ``to_dict()`` output (forbids ``adapt_incl=True``)."""
        if d.get("adapt_incl", False):
            raise ValueError("Defensive2DNetworkSkyProposal forbids adapt_incl=True (precessing L-frame safety)")
        prop = cls(
            R=np.asarray(d["R"], dtype=np.float64),
            gmst=float(d["gmst"]),
            w_prior=float(d["w_prior"]),
            w_ring=float(d["w_ring"]),
            w_gmm=float(d["w_gmm"]),
            n_components=int(d["n_components"]),
            cov_inflate=float(d["cov_inflate"]),
        )
        if d.get("fitted", False):
            prop.phi_shift = float(d["phi_shift"])
            prop.ring_w = np.asarray(d["ring_w"], dtype=np.float64)
            prop.ring_mu = np.asarray(d["ring_mu"], dtype=np.float64)
            prop.ring_sd = np.asarray(d["ring_sd"], dtype=np.float64)
            prop.gmm_w = np.asarray(d["gmm_w"], dtype=np.float64)
            prop.gmm_mu = np.asarray(d["gmm_mu"], dtype=np.float64)
            prop.gmm_covs = np.asarray(d["gmm_covs"], dtype=np.float64)
            if "gmm_chol" in d and "gmm_inv" in d and "gmm_lnorm" in d:
                prop.gmm_chol = np.asarray(d["gmm_chol"], dtype=np.float64)
                prop.gmm_inv = np.asarray(d["gmm_inv"], dtype=np.float64)
                prop.gmm_lnorm = np.asarray(d["gmm_lnorm"], dtype=np.float64)
            else:
                prop._set_gmm_covs(prop.gmm_covs)
            prop.is_fitted = True
        return prop


# ---------------------------------------------------------------------------------------
# The pilot, shared by both GPU backends: they supply only the likelihood of the draws.
# ---------------------------------------------------------------------------------------
def draw_pilot_point(prev: Defensive2DNetworkSkyProposal | None, n: int, seed: int) -> dict[str, np.ndarray]:
    """``n`` pilot draws of one point: network sky from the prior (``prev`` None, stage 1) or
    from the previous stage's mixture, then isotropic orientation.  ``log_pq`` is
    log(p_sky / q_sky): 0 for prior draws, ``-log(4 pi) - log q`` for mixture draws."""
    rng = np.random.default_rng(int(seed))
    n = int(n)
    if prev is None:
        ct = rng.uniform(-1.0, 1.0, n)
        ph = rng.uniform(0.0, 2.0 * np.pi, n)
        log_pq = np.zeros(n, dtype=np.float64)
    else:
        ct, ph, log_pq = prev.sample_network(n, rng)
    incl = np.arccos(rng.uniform(-1.0, 1.0, n))
    phi_orb = rng.uniform(0.0, 2.0 * np.pi, n)
    psi = rng.uniform(0.0, np.pi, n)
    return {"ct": ct, "ph": ph, "incl": incl, "phi_orb": phi_orb, "psi": psi, "log_pq": log_pq}


def pilot_log_weights(lnL: np.ndarray, log_pq: np.ndarray) -> np.ndarray:
    """Importance weight of a pilot draw: integrand (likelihood) times p/q."""
    return np.asarray(lnL, dtype=np.float64) + np.asarray(log_pq, dtype=np.float64)


def run_pilot(
    items: Sequence[tuple[Any, Any]],
    eval_lnL: Callable[[Any, dict[str, np.ndarray]], np.ndarray],
    settings: dict[str, int],
    run_seed: int,
    R,
    gmst: float,
    n_draws: int | None = None,
    keep_draws: bool = False,
):
    """Fit the run's sky proposal from pilot points ``items = [(row, payload), ...]``.

    Stage 1 draws the sky from the prior; each later stage draws it from the previous stage's
    fit (whose prior component keeps p/q <= 1/w_prior) and refits.  Every draw is weighted by
    ``pilot_log_weights(lnL, log_pq)``; each point's weights are normalized to sum 1, so every
    point counts equally in the fit.  The number of stages is ``settings["pilot_stages"]``
    alone.  ``eval_lnL(payload, draws)`` is the backend's likelihood of the draws.

    Returns ``(proposal or None, diagnostics, kept)``; ``kept`` holds every stage's draws with
    ``lnL`` and ``log_w`` when ``keep_draws``.  None when a stage has no finite weight."""
    n = int(settings["pilot_draws"] if n_draws is None else n_draws)
    rows = [row for row, _ in items]
    diag: dict[str, Any] = {"draws_per_point": n, "points": len(items), "stages": []}
    kept: list[list[dict[str, np.ndarray]]] = []
    prop: Defensive2DNetworkSkyProposal | None = None
    for stage in range(1, int(settings["pilot_stages"]) + 1):
        t0 = time.monotonic()
        cts, phs, lws, kish, kept_stage = [], [], [], [], []
        for idx, (row, payload) in enumerate(items):
            d = draw_pilot_point(prop, n, pilot_draw_seed(run_seed, stage, idx, row))
            lnL = np.asarray(eval_lnL(payload, d), dtype=np.float64)
            lw = pilot_log_weights(lnL, d["log_pq"])
            if keep_draws:
                kept_stage.append(dict(d, lnL=lnL, log_w=lw))
            fin = np.isfinite(lw)
            if not np.any(fin):
                kish.append(0.0)
                continue
            rel = np.where(fin, lw - logsumexp(lw[fin]), -np.inf)
            kish.append(float(1.0 / np.sum(np.exp(2.0 * rel[fin]))))
            cts.append(d["ct"])
            phs.append(d["ph"])
            lws.append(rel)
        kept.append(kept_stage)
        rec: dict[str, Any] = {"stage": stage, "kish_neff_per_point": [round(k, 3) for k in kish]}
        diag["stages"].append(rec)
        if not cts:
            rec["t_s"] = round(time.monotonic() - t0, 3)
            return None, diag, kept
        new = Defensive2DNetworkSkyProposal(R=R, gmst=gmst, n_components=int(settings["sky_components"]))
        new.fit(np.concatenate(cts), np.concatenate(phs), np.concatenate(lws),
                seed=pilot_fit_seed(run_seed, stage, rows), resample=int(settings["pilot_resample"]))
        rec.update(new.fit_diagnostics or {})
        rec["t_s"] = round(time.monotonic() - t0, 3)
        prop = new
    return prop, diag, kept


# Leading non-grid columns of a plan file: stream, index, ok, ln_pq, mc, delta, s1z, s2z.
_PLAN_LEADING_COLUMNS = 8


def pilot_version(run_dir: str, sky_refit: str, lease_version: int) -> int:
    """The version whose plan holds the pilot points: the lease's under sky_refit "version",
    the run's first planned version under "once" (whichever lease a worker holds first)."""
    if sky_refit == "version":
        return int(lease_version)
    vers = sorted({int(os.path.basename(f)[6:8]) for f in glob.glob(os.path.join(run_dir, "plans", "plan-v*-i*-i*.dat"))})
    return vers[0] if vers else int(lease_version)


def plan_pilot_rows(run_dir: str, version: int, n: int) -> list[tuple[float, ...]]:
    """Grid rows of the first ``n`` keys of ``version``'s plan that have a point (ok = 1), in
    the plan's order.  These are the leading rows of the version's first lease at its first
    start, and they do not depend on which lease a worker holds, so every worker fits the same
    proposal.  Empty if the run directory has no plan for the version."""
    out: list[tuple[float, ...]] = []
    for f in sorted(glob.glob(os.path.join(run_dir, "plans", "plan-v%02d-i*-i*.dat" % int(version)))):
        part = np.loadtxt(f, comments="#", ndmin=2)
        for r in part:
            if int(r[2]) == 1:
                row = tuple(float(x) for x in r[_PLAN_LEADING_COLUMNS:])
                if len(row) not in (8, 10):
                    raise ValueError(f"plan {f!r} has {len(row)} grid columns; expected 8 or 10")
                out.append(row)
                if len(out) == n:
                    return out
    return out


def pilot_items_for_lease(rows: Sequence[tuple[float, ...]], n_lead: int, plan_rows: list[tuple[float, ...]],
                          pilot_points: int, take_lease_row: Callable[[int], Any],
                          precompute: Callable[[tuple[float, ...]], Any], cancelled: Callable[[], bool]):
    """(row, packed) pairs the pilot fits to.  With plan rows: those rows, taken from the
    lease's own leading rows when they are the same (one worker at a first start), else
    precomputed apart from the lease.  Without (no run directory): the lease's leading rows,
    as before the plan was read."""
    if plan_rows and len(plan_rows) <= n_lead and [tuple(r) for r in rows[:len(plan_rows)]] == plan_rows:
        idxs = list(range(len(plan_rows)))
    elif plan_rows:
        items = []
        for row in plan_rows:
            if cancelled():
                break
            items.append((row, precompute(row)))
        return items
    else:
        idxs = list(range(min(int(pilot_points), int(n_lead))))
    items = []
    for idx in idxs:
        if cancelled():
            break
        items.append((tuple(rows[idx]), take_lease_row(idx)))
    return items


def sky_sha16(raw: bytes) -> str:
    """The name a row gives its sky proposal: the first 16 hex digits of the sha256 of the
    proposal file's bytes."""
    return hashlib.sha256(raw).hexdigest()[:16]


def sky_dict_sha16(d: dict[str, Any]) -> str:
    """The name of a proposal given as a dict in engine.json (sky_proposal_dict)."""
    return "dict-" + sky_sha16(json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def load_proposal_file(path: str, fit_settings: dict[str, Any]) -> Defensive2DNetworkSkyProposal:
    """The proposal in the artifact ``path``, with ``source_sha16`` set to the name rows give it."""
    with open(path, "rb") as fh:
        raw = fh.read()
    prop = proposal_from_artifact(json.loads(raw.decode("utf-8")), fit_settings, path)
    prop.source_sha16 = sky_sha16(raw)
    return prop


def verify_sky_records(run_dir: str, rows: dict, engine: dict[str, Any]) -> dict[str, Any]:
    """Check the sky proposal each row names (field ``sky``) against the run's files: every
    name must be the hash of a proposal file in ``artifacts/`` (or of engine.json's
    sky_proposal_file or sky_proposal_dict), and the rows of one version must name one
    proposal.  Rows without the field (other backends, runs made before it) are counted."""
    known: dict[str, str] = {}
    paths = sorted(glob.glob(os.path.join(run_dir, "artifacts", "sky_proposal*.json")))
    if engine.get("sky_proposal_file"):
        paths.append(str(engine["sky_proposal_file"]))
    for p in paths:
        if os.path.exists(p):
            with open(p, "rb") as fh:
                known[sky_sha16(fh.read())] = os.path.basename(p)
    if engine.get("sky_proposal_dict") is not None:
        known[sky_dict_sha16(dict(engine["sky_proposal_dict"]))] = "engine.json:sky_proposal_dict"
    by_version: dict[int, set] = {}
    unknown, without = set(), 0
    for key, r in rows.items():
        name = r.get("sky")
        if name is None:
            without += 1
            continue
        by_version.setdefault(int(key[0]), set()).add(name)
        if name not in known:
            unknown.add(name)
    two = sorted(v for v, names in by_version.items() if len(names) > 1)
    return dict(files={v: k for k, v in known.items()}, rows_named=len(rows) - without, rows_unnamed=without,
                unknown=sorted(unknown), versions_with_two=two,
                per_version={str(v): sorted(n) for v, n in sorted(by_version.items())},
                ok=not unknown and not two)


def _shard_rows(run_dir: str) -> list[dict[str, Any]]:
    """Every whole row of the run's shards (a torn last line is skipped)."""
    out = []
    for f in sorted(glob.glob(os.path.join(run_dir, "ledger", "shard-*.jsonl"))):
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def target_reference(run_dir: str, version: int) -> float | None:
    """The reference of a target-sigma depth rule for rows of ``version``: the largest ln L of
    the OK rows of earlier versions.  Those versions are complete before ``version`` has a
    lease, so every worker, and every restart, reads the same number.  None for the first."""
    best = None
    for r in _shard_rows(run_dir):
        try:
            v, lnl = int(r["v"]), r.get("lnL")
        except (KeyError, TypeError, ValueError):
            continue
        if v < int(version) and r.get("status") == "OK" and lnl is not None and math.isfinite(float(lnl)):
            best = float(lnl) if best is None else max(best, float(lnl))
    return best


def floor_ntotal(min_draws: int, tile: int) -> int:
    """Draws at the first tile end at or past ``min_draws``: where a row with no depth
    reference stops under target_unreferenced "floor" (n_max_samples caps it)."""
    return -(-int(min_draws) // int(tile)) * int(tile)


def verify_target_refs(rows: dict, floor_range: tuple[int, int] | None = None) -> dict[str, Any]:
    """Check the reference each row of a depth rule records (field ``target_ref``) against the
    ledger: it must be the largest ln L of the OK rows of earlier versions.

    ``floor_range`` (target_unreferenced "floor"): every OK row must record its reference, a
    missing one read as none, and an OK row with none must have drawn within the range, ends
    included: the floor, and floor_ntotal."""
    best: dict[int, float] = {}
    for (v, _s, _i), r in rows.items():
        lnl = r.get("lnL")
        if r.get("status") == "OK" and lnl is not None and math.isfinite(float(lnl)):
            best[int(v)] = max(best.get(int(v), -math.inf), float(lnl))
    bad, named, at_floor, floor_wrong = {}, 0, 0, {}
    for (v, _s, _i), r in rows.items():
        earlier = [x for w, x in best.items() if w < int(v)]
        want = max(earlier) if earlier else None
        if floor_range is not None and r.get("status") == "OK":
            if want is None:
                at_floor += 1
                nt = r.get("ntotal")
                if nt is None or not floor_range[0] <= int(nt) <= floor_range[1]:
                    floor_wrong.setdefault(str(v), nt)
            if r.get("target_ref") != want:
                bad.setdefault(str(v), dict(recorded=r.get("target_ref"), want=want))
        if "target_ref" not in r:
            continue
        named += 1
        if r["target_ref"] != want:
            bad.setdefault(str(v), dict(recorded=r["target_ref"], want=want))
    out = dict(rows_named=named, versions_wrong=bad, ok=not bad and not floor_wrong)
    if floor_range is not None:
        out.update(rows_unreferenced=at_floor, floor_draws=list(floor_range), versions_off_floor=floor_wrong)
    return out


def write_json_if_absent(path: str, payload: dict[str, Any]) -> None:
    """Create ``path`` holding ``payload`` unless it exists.  The text is written and synced
    under a name of this host and process, then linked, as spool.create_exclusive does: the
    file is never seen without its content, and a node lost after the link leaves the file
    whole.  Workers on hosts that share the directory may share a pid, so the host is in
    the name."""
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, ".%s.%s.%d.tmp" % (os.path.basename(path), socket.gethostname(), os.getpid()))
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        os.remove(tmp)


def proposal_artifact(prop: Defensive2DNetworkSkyProposal, fit_settings: dict[str, Any],
                      diagnostics: dict[str, Any] | None) -> dict[str, Any]:
    """The content of artifacts/sky_proposal.json: the proposal, the settings it was fitted
    with, and the pilot's diagnostics."""
    return dict(prop.to_dict(), fit_settings=dict(fit_settings), pilot=diagnostics)


def proposal_from_artifact(d: dict[str, Any], fit_settings: dict[str, Any], source: str) -> Defensive2DNetworkSkyProposal:
    """Load a frozen proposal; fail closed unless it was fitted with ``fit_settings``."""
    got = d.get("fit_settings")
    if got != dict(fit_settings):
        raise RuntimeError(
            f"sky proposal {source} was fitted with settings {got!r}, but this run's are {dict(fit_settings)!r}; "
            f"a run's rows must all use one proposal (fail-closed)")
    return Defensive2DNetworkSkyProposal.from_dict(d)
