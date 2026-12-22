"""Pure-CuPy GPU-resident tiled NoLoop backend with 2D network sky IS or tiled AV."""

from __future__ import annotations

from collections import deque
import json
import math
import os
import time
from typing import Any, Sequence

import numpy as np

from RIFT.ledger.backends._cpu_precompute import SpawnPrecomputePool, parse_ile_event_config, parse_lease_header
from RIFT.ledger.backends._sky_proposal import (
    Defensive2DNetworkSkyProposal,
    build_network_frame,
    pilot_settings,
    proposal_artifact,
    proposal_from_artifact,
    run_pilot,
    run_seed_from_meta,
    load_proposal_file,
    pilot_items_for_lease,
    pilot_version,
    plan_pilot_rows,
    floor_ntotal,
    sky_dict_sha16,
    target_reference,
    write_json_if_absent,
)
from RIFT.ledger.backends.base import ResidentBackend, block_gpu_stacks, lease_rows_from_meta
from RIFT.ledger.extrinsic import distance_log_density, draw_distance, draw_time, reservoir_step, validate_draws

# Stream of the extrinsic draws' own uniforms, apart from the row's (extrinsic.reservoir_step).
_EXTR_STREAM = 0x45585452

_LOG_2PI = float(math.log(2.0 * math.pi))
_LOG_4PI = float(math.log(4.0 * math.pi))

# Tile size of the CuPy integrator: the draws of a row are made tile by tile from one stream,
# so the tile size changes the rows.  An engine.json key (bin/rift-run --resident-cupy-tile).
CUPY_DEFAULTS = {"cupy_tile": 4096, "sky_refit": "once", "target_sigma": None, "target_min_draws": None,
                 "target_depth": None, "target_unreferenced": None, "extrinsic_draws": None,
                 "time_quadrature": None}
SKY_REFIT_CHOICES = ("once", "version")
# Rules for a row's time integral supported on rift_O4c NoLoop.
TIME_QUADRATURE_CHOICES = ("simpson", "bandlimited")
# A row stopped at a target sigma also needs this Kish n_eff: below it the delta-method sigma
# under-reports the error several times (RIFT_roboto_paper RESULTS_resident_ref1_20261206.md).
TARGET_MIN_NEFF = 10.0
# Draws a row makes before it may stop at a target sigma, unless the run sets another number.
# A row that has not yet drawn near a narrow peak reports a small sigma and reads low, so a stop
# picks out such rows.  On a toy whose proposal missed the peak, rows stopped at target 0.1 with
# no floor read 0.26 nat low against 0.03 for fixed draws.  With a floor a stopped row reads no
# lower than a fixed row of the floor's draws (RIFT_roboto_paper DESIGN_resident_target_sigma_20261208.md).
# 65536 is the fixed draw count of certified runs cert1-cert7, so the default never does worse.
TARGET_MIN_DRAWS_DEFAULT = 65536
# With a target sigma, a row whose ln L reads more than this many nats below the run's reference
# (the largest ln L of the earlier versions' rows) stops at the floor.  RO, 2026-12-08: "use 20
# nats"; in run tsig1 the rows below 20 nat were 27% of the rows and about 30% of the draws.
TARGET_DEPTH_DEFAULT = 20.0
TARGET_UNREFERENCED_CHOICES = ("floor", "target")


def target_sigma_met(sw: float, sw2: float, n: int, target: float | None) -> tuple[bool, float, float]:
    """(met, sigma, n_eff) of an importance-sampling row after ``n`` draws whose weights sum to
    ``sw`` and whose squared weights sum to ``sw2`` (both in one common scale).  ``met`` is True
    when ``target`` is set, sigma <= target and n_eff >= TARGET_MIN_NEFF."""
    neff = (sw * sw) / max(sw2, 1e-300) if sw > 0.0 else 0.0
    sigma = float(math.sqrt(max(1.0 / max(neff, 1e-12) - 1.0 / float(n), 0.0)))
    met = target is not None and sw > 0.0 and sigma <= target and neff >= TARGET_MIN_NEFF
    return bool(met), sigma, neff


def cupy_settings(meta: dict[str, Any] | None, first_start: bool = False) -> dict[str, Any]:
    """The CuPy backend's engine settings from run metadata, defaults filled in, validated.

    sky_refit: "once" fits one sky proposal, on the pilot of the run's first lease.  "version"
    fits one for each version, on the pilot of that version's first lease, and a row uses the
    proposal of its key's version.  A record without the setting predates it and means "once".

    target_sigma: None draws n_max_samples for every row.  A number stops a row at the end of
    the first tile, after at least target_min_draws draws, where its sigma is at or below the
    target and its n_eff at least TARGET_MIN_NEFF; n_max_samples stays the cap, and the row's
    ntotal is the draws made.  target_min_draws defaults to TARGET_MIN_DRAWS_DEFAULT and is
    None without a target.

    target_depth: with a target, a row that reads more than this many nats below the reference
    (rows of earlier versions; see target_reference) stops at the floor.  A first start
    (``first_start``, bin/rift-run) fills TARGET_DEPTH_DEFAULT; a record without it predates the
    setting and means no depth rule.

    target_unreferenced: with a depth rule, what a row with no reference does (the first
    version, or a version with no OK rows before it).  "floor" makes the draws of the first tile
    end at or past target_min_draws and stops; "target" keeps the plain target.  A first start
    with a depth rule fills "floor" (RO, 2026-12-08, provisional); a record without it predates
    the setting and means "target".

    extrinsic_draws: None keeps no extrinsic draws.  K keeps K draws from each frozen-version
    row's importance weights, with time and distance drawn from their conditional posterior, in
    the sidecar beside the row's shard (RIFT/ledger/extrinsic.py).  It changes no row.

    time_quadrature: the rule for each draw's time integral, passed to the NoLoop likelihood.  None
    (a record made before the setting existed, or a run that does not set it) is that function's
    default, Simpson on the 1/srate grid.  Under Simpson a peak narrower than the grid spacing
    weights a draw by where its arrival time falls on the grid, so kept extrinsic draws cluster
    on the grid; "bandlimited" and "peak-local" refine the grid to the peak and remove that.  It
    changes the rows."""
    meta = meta or {}
    val = meta.get("cupy_tile") if meta.get("cupy_tile") is not None else CUPY_DEFAULTS["cupy_tile"]
    if isinstance(val, bool) or float(val) != int(float(val)) or int(float(val)) <= 0:
        raise ValueError(f"cupy_tile must be a positive integer, got {val!r} (fail-closed)")
    refit = meta.get("sky_refit") if meta.get("sky_refit") is not None else CUPY_DEFAULTS["sky_refit"]
    if refit not in SKY_REFIT_CHOICES:
        raise ValueError(f"sky_refit must be one of {SKY_REFIT_CHOICES}, got {refit!r} (fail-closed)")
    tgt = meta.get("target_sigma")
    if tgt is not None and (isinstance(tgt, bool) or not math.isfinite(float(tgt)) or float(tgt) <= 0.0):
        raise ValueError(f"target_sigma must be a positive number or None, got {tgt!r} (fail-closed)")
    mind = meta.get("target_min_draws")
    if tgt is None and mind is not None:
        raise ValueError("target_min_draws needs target_sigma (fail-closed)")
    if tgt is not None:
        mind = TARGET_MIN_DRAWS_DEFAULT if mind is None else mind
        if isinstance(mind, bool) or float(mind) != int(float(mind)) or int(float(mind)) <= 0:
            raise ValueError(f"target_min_draws must be a positive integer, got {mind!r} (fail-closed)")
        mind = int(float(mind))
    depth = meta.get("target_depth")
    if tgt is None and depth is not None:
        raise ValueError("target_depth needs target_sigma (fail-closed)")
    if tgt is not None and depth is None and first_start:
        depth = TARGET_DEPTH_DEFAULT
    if depth is not None and (isinstance(depth, bool) or not math.isfinite(float(depth)) or float(depth) <= 0.0):
        raise ValueError(f"target_depth must be a positive number, got {depth!r} (fail-closed)")
    unref = meta.get("target_unreferenced")
    if depth is None and unref is not None:
        raise ValueError("target_unreferenced needs target_depth (fail-closed)")
    if depth is not None and unref is None and first_start:
        unref = "floor"
    if unref is not None and unref not in TARGET_UNREFERENCED_CHOICES:
        raise ValueError(f"target_unreferenced must be one of {TARGET_UNREFERENCED_CHOICES}, got {unref!r} (fail-closed)")
    return {"cupy_tile": int(float(val)), "sky_refit": str(refit),
            "target_sigma": None if tgt is None else float(tgt), "target_min_draws": mind,
            "target_depth": None if depth is None else float(depth), "target_unreferenced": unref,
            "extrinsic_draws": validate_draws(meta.get("extrinsic_draws")),
            "time_quadrature": _validate_time_quadrature(meta.get("time_quadrature"))}


def _validate_time_quadrature(val):
    if val is None:
        return None
    if val not in TIME_QUADRATURE_CHOICES:
        raise ValueError(f"time_quadrature must be one of {TIME_QUADRATURE_CHOICES} or None, got {val!r} (fail-closed)")
    return str(val)


class _PVec:
    """Lightweight extrinsic sample container expected by factored_likelihood."""


def _failed_row(
    point_row: Sequence[float],
    ntotal: int,
    t_pre: float = 0.0,
    t_int: float = 0.0,
    t_like: float = 0.0,
    err: str = "",
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": "FAILED",
        "lnL": float("nan"),
        "sigma": float("nan"),
        "effsamp": 0.0,
        "ntotal": int(ntotal),
        "point": [float(x) for x in point_row],
        "t_pre": float(t_pre),
        "t_int": float(t_int),
        "t_like": float(t_like),
    }
    if err:
        out["error"] = str(err)
    return out


def validate_cupy_event_config(event_cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail closed on unsupported calibration options or missing distance-marginalization lookup table."""
    if (
        int(event_cfg.get("n_cal", 1)) > 1
        or bool(event_cfg.get("calibration_flags"))
        or bool(event_cfg.get("calibration_envelope_directory"))
    ):
        raise ValueError(
            "CupyNoLoop2DSkyBackend does not support calibration marginalization (fail-closed)"
        )
    lut_path = event_cfg.get("distance_marginalization_lookup_table")
    if not event_cfg.get("distance_marginalization") and not lut_path:
        raise ValueError(
            "CupyNoLoop2DSkyBackend requires --distance-marginalization and --distance-marginalization-lookup-table"
        )
    if not lut_path or not os.path.exists(str(lut_path)):
        raise ValueError(
            f"CupyNoLoop2DSkyBackend requires existing --distance-marginalization-lookup-table, got {lut_path!r}"
        )
    with np.load(str(lut_path), allow_pickle=False) as npz:
        lut_phase = bool(np.asarray(npz["phase_marginalization"]).item()) if "phase_marginalization" in npz else False
        if bool(event_cfg.get("phase_marginalization_flag", False)) and not lut_phase:
            raise ValueError(
                "CupyNoLoop2DSkyBackend: --phase-marginalization requested but lookup table has phase_marginalization=False"
            )
        return {
            "path": str(lut_path),
            "phase_marginalization": lut_phase,
            "s_array": np.asarray(npz["s_array"], dtype=np.float64),
            "t_array": np.asarray(npz["t_array"], dtype=np.float64),
            "lnI_array": np.asarray(npz["lnI_array"], dtype=np.float64),
            "bref": float(np.asarray(npz["bref"]).item()),
            "bmax": float(np.asarray(npz["bmax"]).item()),
            "dmin": float(np.asarray(npz["dmin"]).item()) if "dmin" in npz else float(event_cfg["d_min"]),
            "dmax": float(np.asarray(npz["dmax"]).item()) if "dmax" in npz else float(event_cfg["d_max"]),
        }


def _cp_logsumexp(arr, axis: int, cp_mod):
    finite = cp_mod.isfinite(arr)
    mx = cp_mod.max(cp_mod.where(finite, arr, -cp_mod.inf), axis=axis, keepdims=True)
    has_fin = cp_mod.any(finite, axis=axis, keepdims=True)
    mx_safe = cp_mod.where(has_fin, mx, 0.0)
    shifted = cp_mod.where(finite, arr - mx_safe, -cp_mod.inf)
    sm = cp_mod.sum(cp_mod.exp(shifted), axis=axis, keepdims=True)
    res = mx_safe + cp_mod.log(cp_mod.maximum(sm, 1e-300))
    res = cp_mod.where(has_fin, res, -cp_mod.inf)
    return cp_mod.squeeze(res, axis=axis)


def _reflect_cos_cp(c, cp_mod):
    u = cp_mod.mod(c + 1.0, 4.0)
    return cp_mod.where(u <= 2.0, u - 1.0, 3.0 - u)


def _network_to_equatorial_cp(theta_n, phi_n, R_cp, gmst: float, cp_mod):
    st = cp_mod.sin(theta_n)
    v_n = cp_mod.stack([st * cp_mod.cos(phi_n), st * cp_mod.sin(phi_n), cp_mod.cos(theta_n)], axis=-1)
    v_e = v_n @ R_cp
    gha = cp_mod.arctan2(-v_e[..., 1], v_e[..., 0])
    ra = cp_mod.mod(float(gmst) - gha, 2.0 * np.pi)
    dec = cp_mod.arctan2(v_e[..., 2], cp_mod.hypot(v_e[..., 0], v_e[..., 1]))
    return ra, dec


def _build_distmarg_cupy(lut: dict[str, Any], event_cfg: dict[str, Any], dist_mpc_ref: float, cp_mod):
    lnI_grid = cp_mod.ascontiguousarray(cp_mod.asarray(lut["lnI_array"], dtype=cp_mod.float64))
    s_arr = lut["s_array"]
    t_arr = lut["t_array"]
    s0 = float(s_arr[0])
    ds = float(s_arr[1] - s_arr[0])
    t0 = float(t_arr[0])
    dt = float(t_arr[1] - t_arr[0])
    smin = float(s_arr[0])
    smax = float(s_arr[-1])
    tmax = float(t_arr[-1])
    ns, nt = lnI_grid.shape
    inv_ds = 1.0 / ds
    inv_dt = 1.0 / dt

    bref = float(lut["bref"])
    sqrt_bmax = float(math.sqrt(float(lut["bmax"])))
    dmin = float(event_cfg.get("d_min", lut["dmin"]))
    dmax = float(event_cfg.get("d_max", lut["dmax"]))
    xmin = float(dist_mpc_ref) / dmax
    xmax = float(dist_mpc_ref) / dmin

    def distmarg_fn(kappa_sq, rho_sq):
        b = rho_sq
        b_pos = b > 0.0
        b_safe = cp_mod.where(b_pos, b, 1.0)
        x0 = cp_mod.where(b_pos, kappa_sq / b_safe, 0.0)
        x0_c = cp_mod.clip(x0, xmin, xmax)
        exp_max = b * x0_c * (x0 - 0.5 * x0_c)

        # Exact EvenBivariateLinearInterpolator coordinate transform (batchmode:5540-5600).
        s = cp_mod.arcsinh(sqrt_bmax * (x0 - xmin)) - cp_mod.arcsinh(sqrt_bmax * (xmax - x0))
        t = cp_mod.arcsinh(cp_mod.maximum(b, 0.0) / bref)

        i_mid = (s - s0) * inv_ds
        j_mid = (t - t0) * inv_dt
        i_lo = cp_mod.floor(i_mid).astype(cp_mod.int64)
        i_hi = cp_mod.ceil(i_mid).astype(cp_mod.int64)
        j_lo = cp_mod.floor(j_mid).astype(cp_mod.int64)
        j_hi = cp_mod.ceil(j_mid).astype(cp_mod.int64)

        in_b = (
            b_pos
            & (s > smin)
            & (s < smax)
            & (t >= t0)
            & (t < tmax)
            & (i_lo >= 0)
            & (i_hi < ns)
            & (j_lo >= 0)
            & (j_hi < nt)
        )
        il = cp_mod.clip(i_lo, 0, ns - 1)
        ih = cp_mod.clip(i_hi, 0, ns - 1)
        jl = cp_mod.clip(j_lo, 0, nt - 1)
        jh = cp_mod.clip(j_hi, 0, nt - 1)
        p = i_mid - il
        q = j_mid - jl
        p_ = 1.0 - p
        q_ = 1.0 - q
        lnI = (
            p_ * q_ * lnI_grid[il, jl]
            + p * q_ * lnI_grid[ih, jl]
            + p_ * q * lnI_grid[il, jh]
            + p * q * lnI_grid[ih, jh]
        )
        return cp_mod.where(in_b, exp_max + lnI, -cp_mod.inf)

    return distmarg_fn


class CupyNoLoop2DSkyBackend(ResidentBackend):
    """GPU-resident tiled CuPy NoLoop integrator with 2D network sky IS or tiled AV fallback."""

    name = "cupy-noloop-2dsky"

    def __init__(self) -> None:
        self._event_cfg: dict[str, Any] | None = None
        self._meta: dict[str, Any] = {}
        self._pool: SpawnPrecomputePool | None = None
        self._cp = None
        self._fl = None
        self._mcsampler_av = None
        self._seed_everything = None
        self._detectors: tuple[str, ...] = ()
        self._deltaT: float = 0.0
        self._q_delta_t: float | None = None
        self._time_quadrature: str | None = None
        self._tref: float = 0.0
        self._gmst: float = 0.0
        self._ref_dist_si: float = 0.0
        self._tvals_cp = None
        self._distmarg_fn = None
        self._phase_marginalization: bool = False
        self._R_net: np.ndarray | None = None
        self._R_net_cp = None
        self._b_tile: int = 4096
        self._sky_proposal_mode: str = "network-2d"
        self._pilot: dict[str, int] = pilot_settings({})
        self._pilot_diagnostics: dict[str, Any] | None = None
        self._run_seed: int = 0
        self._run_dir: str | None = None
        self._sky_prop: Defensive2DNetworkSkyProposal | None = None
        self._sky_cp_cache: dict[str, Any] | None = None
        self._sky_refit: str = "once"
        self._target_sigma: float | None = None
        self._target_min_draws: int = 0
        self._target_depth: float | None = None
        self._target_unref_floor: bool = False
        self._target_refs: dict[int, float | None] = {}     # version -> reference ln L (target_reference)
        self._row_ref_raw: float | None = None               # the row's reference, before the ln L offset
        self._extr_k: int | None = None                       # extrinsic_draws: draws kept per frozen row
        self._extr_kinds: dict[int, bool] = {}                # version -> frozen (draws kept for its rows)
        self._extr_rng: np.random.Generator | None = None     # set per row while draws are kept
        self._extr_slots: dict[str, np.ndarray] | None = None # the reservoir of the row being integrated
        self._ln_dprior = None
        self._row_uploaded = None
        self._sky_version: int | None = None                  # sky_refit "version": whose proposal is in use
        self._sky_by_version: dict[int, Defensive2DNetworkSkyProposal] = {}
        self._lease_overrides: dict[str, Any] = {}
        self._row_idx_queue: dict[tuple[float, ...], deque[int]] = {}
        self._pilot_cache: dict[tuple[float, ...], deque[tuple[dict[str, Any], float]]] = {}
        self._cancel_requested: bool = False
        self._closed: bool = False

    def initialize(self, ile_args: list[str], meta: dict, gpu: str | None = None) -> dict:
        self._meta = dict(meta or {})
        self._event_cfg = parse_ile_event_config(
            ile_args,
            lease_header=self._meta.get("lease_header"),
        )
        lut = validate_cupy_event_config(self._event_cfg)

        # Every setting that changes the proposal or a row comes from the run record (meta is
        # engine.json as resident.py loads it), never from the environment.
        self._sky_proposal_mode = str(self._meta.get("sky_proposal") or "network-2d").strip().lower()
        if self._sky_proposal_mode not in ("network-2d", "none"):
            raise ValueError(f"Unsupported sky_proposal mode {self._sky_proposal_mode!r}")
        self._b_tile = cupy_settings(self._meta)["cupy_tile"]
        self._sky_refit = cupy_settings(self._meta)["sky_refit"]
        self._target_sigma = cupy_settings(self._meta)["target_sigma"]
        if self._target_sigma is not None:
            self._target_min_draws = cupy_settings(self._meta)["target_min_draws"]
            self._target_depth = cupy_settings(self._meta)["target_depth"]
            self._target_unref_floor = cupy_settings(self._meta)["target_unreferenced"] == "floor"
            if self._sky_proposal_mode != "network-2d":
                raise ValueError("target_sigma needs the 2D sky proposal; the AV path stops on its own n_eff (fail-closed)")
            n_max = self._meta.get("n_max_samples", (self._meta.get("config") or {}).get("n_max_samples"))
            if n_max is not None and int(n_max) <= self._target_min_draws:
                raise ValueError(f"target_sigma: n_max_samples {n_max} leaves no draws above target_min_draws "
                                 f"{self._target_min_draws}, so no row could stop early (fail-closed)")
        self._time_quadrature = cupy_settings(self._meta)["time_quadrature"]
        self._extr_k = cupy_settings(self._meta)["extrinsic_draws"]
        if self._extr_k is not None:
            if self._sky_proposal_mode != "network-2d":
                raise ValueError("extrinsic_draws needs the 2D sky proposal (fail-closed)")
        self._pilot = pilot_settings(self._meta)
        self._run_seed = run_seed_from_meta(self._meta)
        self._run_dir = self._meta.get("run_dir")
        self._phase_marginalization = bool(lut["phase_marginalization"])
        if self._extr_k is not None:
            if self._phase_marginalization:
                raise ValueError("extrinsic_draws: the lookup table marginalizes phase, so no row samples it (fail-closed)")
            self._ln_dprior = distance_log_density(self._event_cfg.get("d_prior", "Euclidean"),
                                                   float(self._event_cfg["d_min"]), float(self._event_cfg["d_max"]))

        if self._event_cfg.get("event_time") is None:
            raise ValueError("CupyNoLoop2DSkyBackend requires --event-time")
        self._tref = float(self._event_cfg["event_time"])
        srate_eff = self._event_cfg.get("srate_internal") or self._event_cfg["srate"]
        self._deltaT = 1.0 / float(srate_eff)
        q_factor = int(self._event_cfg.get("q_time_pregrid_factor", 1))
        self._q_delta_t = (self._deltaT / q_factor) if q_factor > 1 else None
        self._detectors = tuple(sorted(self._event_cfg["channel_map"].keys()))

        # Compute GMST, reference distance, and 2-detector network frame purely via CPU LAL.
        import lal
        import lalsimulation as lalsim

        self._gmst = float(lal.GreenwichMeanSiderealTime(self._tref))
        self._R_net = None
        if self._sky_proposal_mode == "network-2d" and len(self._detectors) >= 2:
            loc1 = np.asarray(lalsim.DetectorPrefixToLALDetector(self._detectors[0]).location, dtype=np.float64)
            loc2 = np.asarray(lalsim.DetectorPrefixToLALDetector(self._detectors[1]).location, dtype=np.float64)
            try:
                self._R_net = build_network_frame(loc1, loc2)
            except ValueError:
                self._R_net = None

        # Spawn CPU precompute workers BEFORE touching CuPy / CUDA.
        n_workers = self._meta.get("precompute_workers")
        self._pool = SpawnPrecomputePool(
            self._event_cfg,
            n_workers=int(n_workers) if n_workers is not None else None,
        )

        if gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

        # Fail closed if jax is already loaded, then make `import jax` raise ImportError.
        # No None placeholder in sys.modules: scipy's array-API helpers read
        # sys.modules["jax"].Array and crash on None (Gate 1, 2026-12-05).
        block_gpu_stacks("cupy")

        import cupy as cp

        self._cp = cp
        chk = float(cp.asnumpy((cp.arange(16, dtype=cp.float64) ** 2).sum()))
        if abs(chk - 1240.0) > 1e-9:
            self.close()
            raise RuntimeError(f"CuPy float64 self-check failed: got {chk}")

        import RIFT.likelihood.factored_likelihood as fl

        self._fl = fl
        self._ref_dist_si = float(fl.distMpcRef) * 1e6 * float(lal.PC_SI)
        _half_win = float(self._event_cfg["data_integration_window_half"])
        if hasattr(fl, "marginalization_time_grid"):
            self._tvals_cp = fl.marginalization_time_grid(_half_win, self._deltaT, xpy=cp)
        else:
            _npts = int(2.0 * _half_win / self._deltaT)
            self._tvals_cp = (cp.arange(_npts, dtype=cp.float64) - (_npts // 2)) * float(self._deltaT)
        self._distmarg_fn = _build_distmarg_cupy(lut, self._event_cfg, float(fl.distMpcRef), cp)
        if self._R_net is not None:
            self._R_net_cp = cp.asarray(self._R_net, dtype=cp.float64)

        if self._sky_proposal_mode == "none":
            import RIFT.integrators.mcsamplerAdaptiveVolume as mcsamplerAV
            from RIFT.integrators.seeding import seed_everything

            self._mcsampler_av = mcsamplerAV
            self._seed_everything = seed_everything

        self._load_frozen_sky_proposal_if_present()
        self._closed = False
        dev_name = cp.cuda.runtime.getDeviceProperties(0)["name"]
        if isinstance(dev_name, bytes):
            dev_name = dev_name.decode("utf-8", errors="replace")
        return {
            "backend": self.name,
            "device": str(dev_name),
            "sky_proposal": self._sky_proposal_mode,
            "network_frame": self._R_net is not None,
            "b_tile": int(self._b_tile),
            "target_sigma": self._target_sigma,
            "target_min_draws": self._target_min_draws if self._target_sigma is not None else None,
            "target_depth": self._target_depth,
            "target_unreferenced": cupy_settings(self._meta)["target_unreferenced"],
            "extrinsic_draws": self._extr_k,
            "pilot": dict(self._pilot),
            "run_seed": int(self._run_seed),
            "phase_marginalization": bool(self._phase_marginalization),
            "time_interp": str(self._event_cfg["time_interp"]),
            "q_time_pregrid_factor": int(q_factor),
            "n_workers": self._pool.n_workers,
        }

    def _artifact_proposal_path(self) -> str | None:
        if not self._run_dir:
            return None
        if self._sky_refit == "version":
            if self._sky_version is None:
                return None
            return os.path.join(str(self._run_dir), "artifacts", "sky_proposal.v%02d.json" % self._sky_version)
        return os.path.join(str(self._run_dir), "artifacts", "sky_proposal.json")

    def fit_settings(self) -> dict[str, Any]:
        """Settings a frozen sky proposal of this run must have been fitted with.  sky_refit is
        named only when it is not "once", so a proposal fitted before the setting existed loads."""
        out = dict(self._pilot, seed=int(self._run_seed), backend=self.name, cupy_tile=int(self._b_tile))
        if self._sky_refit != "once":
            out.update(sky_refit=self._sky_refit, version=self._sky_version)
        return out

    def _select_sky_version(self, version: int) -> None:
        """sky_refit "version": make the proposal of ``version`` the one in use, loading its
        artifact if this process has not seen it.  No-op under "once"."""
        if self._sky_refit != "version" or version == self._sky_version:
            return
        if self._sky_version is not None and self._sky_prop is not None and self._sky_prop.is_fitted:
            self._sky_by_version[self._sky_version] = self._sky_prop
        self._sky_version = int(version)
        self._sky_prop = self._sky_by_version.get(self._sky_version)
        self._sky_cp_cache = None
        if self._sky_prop is None:
            self._load_frozen_sky_proposal_if_present()

    def _load_frozen_sky_proposal_if_present(self) -> None:
        if self._sky_proposal_mode != "network-2d":
            return
        self._sky_cp_cache = None
        d_override = self._meta.get("sky_proposal_dict")
        if d_override is not None and self._sky_refit == "version":
            raise RuntimeError("sky_proposal_dict gives one proposal; sky_refit 'version' needs one per version (fail-closed)")
        if d_override is not None:
            self._sky_prop = proposal_from_artifact(dict(d_override), self.fit_settings(), "sky_proposal_dict")
            self._sky_prop.source_sha16 = sky_dict_sha16(dict(d_override))
            if self._sky_prop.R is not None:
                self._R_net = np.asarray(self._sky_prop.R, dtype=np.float64)
                self._gmst = float(self._sky_prop.gmst)
                if self._cp is not None:
                    self._R_net_cp = self._cp.asarray(self._R_net, dtype=self._cp.float64)
            return

        file_path = self._meta.get("sky_proposal_file") or self._artifact_proposal_path()
        if file_path and os.path.exists(file_path):
            self._sky_prop = load_proposal_file(file_path, self.fit_settings())
            if self._sky_prop.R is not None:
                self._R_net = np.asarray(self._sky_prop.R, dtype=np.float64)
                self._gmst = float(self._sky_prop.gmst)
                if self._cp is not None:
                    self._R_net_cp = self._cp.asarray(self._R_net, dtype=self._cp.float64)

    def _upload_packed_once(self, pk: dict[str, Any]):
        """Upload intrinsic Q/U/V arrays to GPU ONCE per intrinsic point (outside tile loop)."""
        cp = self._cp
        lookup_nk = {det: np.asarray(pk[det][4], dtype=np.int32) for det in self._detectors}
        rholms_arr = {
            det: cp.ascontiguousarray(cp.asarray(pk[det][0].T, dtype=cp.complex128))
            for det in self._detectors
        }
        ct_u_arr = {
            det: cp.ascontiguousarray(cp.asarray(pk[det][1], dtype=cp.complex128))
            for det in self._detectors
        }
        ct_v_arr = {
            det: cp.ascontiguousarray(cp.asarray(pk[det][2], dtype=cp.complex128))
            for det in self._detectors
        }
        ep_dict = {det: float(pk[det][3]) for det in self._detectors}
        return lookup_nk, rholms_arr, ct_u_arr, ct_v_arr, ep_dict

    def _eval_uploaded_tile(self, uploaded, ra_cp, dec_cp, phi_cp, incl_cp, psi_cp, **extra):
        lookup_nk, rholms_arr, ct_u_arr, ct_v_arr, ep_dict = uploaded
        pv = _PVec()
        pv.phi = ra_cp
        pv.theta = dec_cp
        pv.phiref = phi_cp
        pv.incl = incl_cp
        pv.psi = psi_cp
        pv.dist = self._cp.full(len(ra_cp), self._ref_dist_si, dtype=self._cp.float64)
        pv.radec = True
        pv.tref = self._tref
        pv.deltaT = self._deltaT
        kwargs: dict[str, Any] = {
            "Lmax": int(self._event_cfg["l_max"]),
            "array_output": True,
            "xpy": self._cp,
            "loglikelihood": self._distmarg_fn,
            "phase_marginalization": bool(self._phase_marginalization),
            "time_interp": str(self._event_cfg["time_interp"]),
        }
        if self._q_delta_t is not None:
            kwargs["q_deltaT"] = float(self._q_delta_t)
        if self._time_quadrature is not None and not extra.get("return_lnLt"):
            kwargs["time_quadrature"] = self._time_quadrature      # ln L(t) on the grid takes no integral
        kwargs.update(extra)
        return self._fl.DiscreteFactoredLogLikelihoodViaArrayVectorNoLoop(
            self._tvals_cp,
            pv,
            lookup_nk,
            rholms_arr,
            ct_u_arr,
            ct_v_arr,
            ep_dict,
            **kwargs,
        )

    def eval_noloop_tiled(self, pk: dict[str, Any], ra_cp, dec_cp, phi_cp, incl_cp, psi_cp):
        """Evaluate extrinsic arrays in tiles of ``B_tile``, uploading Q/U/V once per intrinsic point."""
        uploaded = self._upload_packed_once(pk)
        n_tot = int(len(ra_cp))
        out = self._cp.empty(n_tot, dtype=self._cp.float64)
        for s0 in range(0, n_tot, self._b_tile):
            s1 = min(s0 + self._b_tile, n_tot)
            out[s0:s1] = self._eval_uploaded_tile(
                uploaded,
                ra_cp[s0:s1],
                dec_cp[s0:s1],
                phi_cp[s0:s1],
                incl_cp[s0:s1],
                psi_cp[s0:s1],
            )
        return out

    def _fit_sky_proposal_from_pilot(self, pilot_items: list[tuple[tuple[float, ...], dict[str, Any]]]) -> None:
        if self._R_net_cp is None or not pilot_items:
            return
        cp = self._cp
        valid_items = [(row, pk) for row, pk in pilot_items if "_error" not in pk]
        if not valid_items:
            return

        def eval_lnL(pk, d):
            """The GPU part of the pilot: the likelihood of one point's draws (shared NumPy
            code in _sky_proposal.run_pilot draws them and fits)."""
            ra_c, dec_c = _network_to_equatorial_cp(
                cp.arccos(cp.clip(cp.asarray(d["ct"], dtype=cp.float64), -1.0, 1.0)),
                cp.asarray(d["ph"], dtype=cp.float64),
                self._R_net_cp,
                self._gmst,
                cp,
            )
            return cp.asnumpy(
                self.eval_noloop_tiled(
                    pk,
                    ra_c,
                    dec_c,
                    cp.asarray(d["phi_orb"], dtype=cp.float64),
                    cp.asarray(d["incl"], dtype=cp.float64),
                    cp.asarray(d["psi"], dtype=cp.float64),
                )
            )

        prop, diag, _ = run_pilot(valid_items, eval_lnL, self._pilot, self._run_seed, self._R_net, self._gmst)
        self._pilot_diagnostics = diag
        print("[cupy-noloop] pilot %s" % json.dumps(diag, sort_keys=True), flush=True)
        if prop is None:
            return
        self._sky_prop = prop
        self._sky_cp_cache = None
        if self._sky_version is not None:
            self._sky_by_version[self._sky_version] = prop

        art_path = self._artifact_proposal_path()
        if art_path:
            write_json_if_absent(art_path, proposal_artifact(prop, self.fit_settings(), diag))
            if os.path.exists(art_path):
                self._sky_prop = load_proposal_file(art_path, self.fit_settings())
                if self._sky_version is not None:
                    self._sky_by_version[self._sky_version] = self._sky_prop

    def _get_sky_gpu_cache(self) -> dict[str, Any]:
        if self._sky_cp_cache is not None:
            return self._sky_cp_cache
        assert self._sky_prop is not None and self._sky_prop.is_fitted
        cp = self._cp
        prop = self._sky_prop
        m_r, s_r, m_g, s_g, j_g = prop.image_offsets()
        ring_w_cp = cp.asarray(prop.ring_w, dtype=cp.float64)
        gmm_w_cp = cp.asarray(prop.gmm_w, dtype=cp.float64)
        self._sky_cp_cache = {
            "w_prior": float(prop.w_prior),
            "w_ring": float(prop.w_ring),
            "w_gmm": float(prop.w_gmm),
            "phi_shift": float(prop.phi_shift),
            "ring_cdf": cp.cumsum(ring_w_cp),
            "log_ring_w": cp.log(cp.maximum(ring_w_cp, 1e-300)),
            "ring_mu": cp.asarray(prop.ring_mu, dtype=cp.float64),
            "ring_sd": cp.asarray(prop.ring_sd, dtype=cp.float64),
            "gmm_cdf": cp.cumsum(gmm_w_cp),
            "log_gmm_w": cp.log(cp.maximum(gmm_w_cp, 1e-300)),
            "gmm_mu": cp.asarray(prop.gmm_mu, dtype=cp.float64),
            "gmm_chol": cp.asarray(prop.gmm_chol, dtype=cp.float64),
            "gmm_inv": cp.asarray(prop.gmm_inv, dtype=cp.float64),
            "gmm_lnorm": cp.asarray(prop.gmm_lnorm, dtype=cp.float64),
            "m_r": cp.asarray(m_r, dtype=cp.float64),
            "s_r": cp.asarray(s_r, dtype=cp.float64),
            "m_g": cp.asarray(m_g, dtype=cp.float64),
            "s_g": cp.asarray(s_g, dtype=cp.float64),
            "j_g": cp.asarray(j_g, dtype=cp.float64),
        }
        return self._sky_cp_cache

    def _draw_2d_sky_tile_cp(self, n_cur: int, rng):
        cp = self._cp
        sc = self._get_sky_gpu_cache()
        w_p = sc["w_prior"]
        w_r = sc["w_ring"]
        w_g = sc["w_gmm"]

        u_s = rng.random(n_cur, dtype=cp.float64)
        ct_p = rng.uniform(-1.0, 1.0, n_cur, dtype=cp.float64)
        ph_p = rng.uniform(0.0, 2.0 * np.pi, n_cur, dtype=cp.float64)

        rc = cp.minimum(cp.searchsorted(sc["ring_cdf"], rng.random(n_cur, dtype=cp.float64), side="right"), len(sc["ring_mu"]) - 1)
        ct_r = _reflect_cos_cp(sc["ring_mu"][rc] + sc["ring_sd"][rc] * rng.standard_normal(n_cur, dtype=cp.float64), cp)
        ph_r = ph_p

        gc = cp.minimum(cp.searchsorted(sc["gmm_cdf"], rng.random(n_cur, dtype=cp.float64), side="right"), len(sc["gmm_mu"]) - 1)
        z2 = rng.standard_normal((n_cur, 2), dtype=cp.float64)
        raw_g = sc["gmm_mu"][gc] + cp.einsum("nij,nj->ni", sc["gmm_chol"][gc], z2)
        ct_g = _reflect_cos_cp(raw_g[:, 0], cp)
        ph_g = cp.mod(raw_g[:, 1], 2.0 * np.pi)

        is_p = u_s < w_p
        is_r = (u_s >= w_p) & (u_s < w_p + w_r)
        ct = cp.clip(cp.where(is_p, ct_p, cp.where(is_r, ct_r, ct_g)), -1.0, 1.0)
        ph_s = cp.where(is_p, ph_p, cp.where(is_r, ph_r, ph_g))

        # Exact reflected 1D ring density.
        c_img = sc["s_r"][None, :, None] * ct[None, None, :] + 2.0 * sc["m_r"][None, :, None]
        z_r = (c_img - sc["ring_mu"][:, None, None]) / sc["ring_sd"][:, None, None]
        lp_r_img = -0.5 * _LOG_2PI - cp.log(sc["ring_sd"][:, None, None]) - 0.5 * z_r * z_r
        lp_r = _cp_logsumexp(sc["log_ring_w"][:, None] + _cp_logsumexp(lp_r_img, 1, cp), 0, cp) - _LOG_2PI

        # Exact reflected+periodic 2D GMM density.
        cg = sc["s_g"][None, :, None, None] * ct[None, None, None, :] + 2.0 * sc["m_g"][None, :, None, None]
        dc = cg - sc["gmm_mu"][:, 0, None, None, None]
        dp = (ph_s[None, None, None, :] + 2.0 * np.pi * sc["j_g"][None, None, :, None]) - sc["gmm_mu"][:, 1, None, None, None]
        inv = sc["gmm_inv"]
        qf = (
            inv[:, 0, 0, None, None, None] * dc * dc
            + 2.0 * inv[:, 0, 1, None, None, None] * dc * dp
            + inv[:, 1, 1, None, None, None] * dp * dp
        )
        lp_g_img = sc["gmm_lnorm"][:, None, None, None] - 0.5 * qf
        lp_g_mj = _cp_logsumexp(_cp_logsumexp(lp_g_img, 2, cp), 1, cp)
        lp_g = _cp_logsumexp(sc["log_gmm_w"][:, None] + lp_g_mj, 0, cp)

        lp_terms = []
        if w_p > 0.0:
            lp_terms.append(cp.full(ct.shape, math.log(w_p) - _LOG_4PI, dtype=cp.float64))
        if w_r > 0.0:
            lp_terms.append(math.log(w_r) + lp_r)
        if w_g > 0.0:
            lp_terms.append(math.log(w_g) + lp_g)
        log_q = _cp_logsumexp(cp.stack(lp_terms, axis=0), 0, cp)
        lw_sky = -_LOG_4PI - log_q

        ph_n = cp.mod(ph_s + sc["phi_shift"], 2.0 * np.pi)
        ra_c, dec_c = _network_to_equatorial_cp(cp.arccos(ct), ph_n, self._R_net_cp, self._gmst, cp)

        incl_c = cp.arccos(rng.uniform(-1.0, 1.0, n_cur, dtype=cp.float64))
        phi_c = rng.uniform(0.0, 2.0 * np.pi, n_cur, dtype=cp.float64)
        psi_c = rng.uniform(0.0, np.pi, n_cur, dtype=cp.float64)
        return ra_c, dec_c, phi_c, incl_c, psi_c, lw_sky

    def _integrate_2d_sky_tiled(self, pk: dict[str, Any], key_seed: int, n_tot: int) -> tuple[float, float, float, float, int]:
        """(ln Z, sigma, n_eff, likelihood seconds, draws made).  Tiles come from one stream, so a
        row stopped at a target sigma is the row of n_max_samples = its draws, bit for bit."""
        cp = self._cp
        rng = cp.random.default_rng(int(key_seed))
        uploaded = self._upload_packed_once(pk)
        self._row_uploaded = uploaded if self._extr_rng is not None else None

        m_fin = -np.inf
        sw_fin = 0.0
        sw2_fin = 0.0
        t_like = 0.0
        self._require_2d_sky("_integrate_2d_sky_tiled")
        use_2d = True

        for s0 in range(0, n_tot, self._b_tile):
            n_cur = min(self._b_tile, n_tot - s0)
            if use_2d:
                ra_c, dec_c, phi_c, incl_c, psi_c, lw_sky = self._draw_2d_sky_tile_cp(n_cur, rng)
            else:
                ct = rng.uniform(-1.0, 1.0, n_cur, dtype=cp.float64)
                ra_c = rng.uniform(0.0, 2.0 * np.pi, n_cur, dtype=cp.float64)
                dec_c = cp.arcsin(ct)
                incl_c = cp.arccos(rng.uniform(-1.0, 1.0, n_cur, dtype=cp.float64))
                phi_c = rng.uniform(0.0, 2.0 * np.pi, n_cur, dtype=cp.float64)
                psi_c = rng.uniform(0.0, np.pi, n_cur, dtype=cp.float64)
                lw_sky = cp.zeros(n_cur, dtype=cp.float64)

            tl0 = time.monotonic()
            lnL_c = self._eval_uploaded_tile(uploaded, ra_c, dec_c, phi_c, incl_c, psi_c)
            cp.cuda.Stream.null.synchronize()
            t_like += time.monotonic() - tl0

            lw = lnL_c + lw_sky
            fin = cp.isfinite(lw)
            if not bool(cp.any(fin)):
                continue
            m_c = float(cp.max(cp.where(fin, lw, -cp.inf)))
            m_new = m_c if sw_fin == 0.0 else max(m_fin, m_c)
            sp = math.exp(m_fin - m_new) if sw_fin > 0.0 else 0.0
            wc = cp.where(fin, cp.exp(cp.where(fin, lw - m_new, -1000.0)), 0.0)
            if self._extr_rng is not None:
                self._extr_keep(sw_fin * sp, wc, (ra_c, dec_c, phi_c, incl_c, psi_c, lnL_c))
            sw_fin = sw_fin * sp + float(cp.sum(wc))
            sw2_fin = sw2_fin * (sp * sp) + float(cp.sum(wc * wc))
            m_fin = m_new
            if self._target_sigma is not None and self._target_min_draws <= s0 + n_cur < n_tot:
                met = target_sigma_met(sw_fin, sw2_fin, s0 + n_cur, self._target_sigma)[0]
                if not met and self._row_ref_raw is not None and self._target_depth is not None:
                    ln_now = m_fin + math.log(sw_fin / float(s0 + n_cur)) if sw_fin > 0.0 else -math.inf
                    met = self._row_ref_raw - ln_now > self._target_depth
                if met:
                    n_tot = s0 + n_cur
                    break

        if sw_fin <= 0.0:
            self._extr_slots = None
            return -float("inf"), float("inf"), 0.0, t_like, n_tot

        lnZ = m_fin + float(math.log(sw_fin / float(n_tot)))
        _, sigma, neff = target_sigma_met(sw_fin, sw2_fin, n_tot, None)
        return lnZ, sigma, neff, t_like, n_tot

    _EXTR_NAMES = ("ra", "dec", "phiorb", "incl", "psi", "lnL_marg")

    def _extr_keep(self, s_old: float, wc, arrays) -> None:
        """One tile of the reservoir of the row's draws (extrinsic.reservoir_step)."""
        take, idx = reservoir_step(self._extr_rng, int(self._extr_k), s_old, wc, self._cp)
        if idx is None:
            return
        if self._extr_slots is None:
            self._extr_slots = {k: np.full(int(self._extr_k), np.nan) for k in self._EXTR_NAMES}
        for name, arr in zip(self._EXTR_NAMES, arrays):
            got = arr[idx]
            self._extr_slots[name][take] = np.asarray(got.get() if hasattr(got, "get") else got, dtype=float)

    def _lnLt_terms(self, uploaded, slots: dict[str, np.ndarray]):
        """kappa(t) (shape (k, n_time)) and rho (shape (k,)) of the kept draws at the reference
        distance, on the row integral's time grid: the two terms of ln L(t, D) =
        kappa(t) x - rho x^2 / 2, x = d_ref / D.  Returned as NumPy arrays."""
        cp = self._cp
        got: dict[str, Any] = {}

        def capture(kappa_sq, rho_sq):
            got["kappa"], got["rho"] = cp.array(kappa_sq), cp.array(rho_sq[:, 0])
            return kappa_sq

        self._eval_uploaded_tile(
            uploaded, *(cp.asarray(slots[n], dtype=cp.float64) for n in ("ra", "dec", "phiorb", "incl", "psi")),
            loglikelihood=capture, return_lnLt=True)
        as_np = (lambda a: a.get()) if hasattr(got["kappa"], "get") else np.asarray
        tv = self._tvals_cp
        return as_np(tv) if hasattr(tv, "get") else np.asarray(tv), as_np(got["kappa"]), as_np(got["rho"])

    def _extrinsic_draws(self, uploaded) -> dict[str, list] | None:
        """Time and distance of each kept draw from their conditional posterior: t from the
        distance-marginalized ln L(t), with kappa(t) reconstructed between the row's time-grid
        knots from its band limit (extrinsic.draw_time), then D given kappa(t), rho."""
        t0 = time.monotonic()
        slots, rng = self._extr_slots, self._extr_rng
        if slots is None or not np.all(np.isfinite(slots["ra"])):
            return None
        tvals, kappa, rho = self._lnLt_terms(uploaded, slots)
        t_draw, k_at = draw_time(tvals, kappa, rho, self._distmarg_np, rng)
        d_ref = float(self._fl.distMpcRef)
        dist, lni = draw_distance(k_at, rho, float(self._event_cfg["d_min"]), float(self._event_cfg["d_max"]),
                                  d_ref, self._ln_dprior, rng)
        lut = np.asarray(self._distmarg_np(k_at, rho), dtype=float)
        x = d_ref / dist
        out = {k: [float(v) for v in slots[k]] for k in ("ra", "dec", "phiorb", "incl", "psi")}
        out.update(tgeo=[float(v) for v in t_draw], dist=[float(v) for v in dist],
                   lnL_draw=[float(v) for v in k_at * x - 0.5 * rho * x * x],
                   dist_check=float(np.max(np.abs(lni - lut))), t_s=float(time.monotonic() - t0))
        return out

    def _distmarg_np(self, kappa, rho):
        """The backend's distance-marginalized ln L at NumPy arrays (on the GPU and back)."""
        cp = self._cp
        val = self._distmarg_fn(cp.asarray(kappa, dtype=cp.float64), cp.asarray(np.ascontiguousarray(rho), dtype=cp.float64))
        return val.get() if hasattr(val, "get") else np.asarray(val)

    def _keeps_extrinsic(self, version: int) -> bool:
        """Draws are kept for rows of frozen versions: the proposal artifact of ``version`` says
        kind "frozen".  Read once per version."""
        if self._extr_k is None or not self._run_dir:
            return False
        if version not in self._extr_kinds:
            import glob as _glob
            arts = sorted(_glob.glob(os.path.join(str(self._run_dir), "artifacts", "proposal-v%02d-*.json" % int(version))))
            self._extr_kinds[version] = bool(arts) and json.load(open(arts[0])).get("kind") == "frozen"
        return self._extr_kinds[version]

    def _integrate_av_tiled(self, pk: dict[str, Any], key_seed: int, n_tot: int) -> tuple[float, float, float, float]:
        cp = self._cp
        assert self._mcsampler_av is not None and self._seed_everything is not None
        self._seed_everything(int(key_seed) & 0xFFFFFFFF, verbose=False)

        sampler = self._mcsampler_av.MCSampler()
        sampler.xpy = cp
        adaptive = not bool(self._event_cfg.get("no_adapt", False))

        def _const_pdf(c: float):
            return lambda x, _c=c: cp.full(x.shape, _c, dtype=cp.float64) if hasattr(x, "shape") else float(_c)

        sampler.add_parameter(
            "right_ascension",
            pdf=_const_pdf(1.0 / (2.0 * np.pi)),
            cdf_inv=None,
            left_limit=0.0,
            right_limit=2.0 * np.pi,
            prior_pdf=_const_pdf(1.0 / (2.0 * np.pi)),
            adaptive_sampling=adaptive,
        )
        sampler.add_parameter(
            "declination",
            pdf=_const_pdf(0.5),
            cdf_inv=None,
            left_limit=-1.0,
            right_limit=1.0,
            prior_pdf=_const_pdf(0.5),
            adaptive_sampling=adaptive,
        )
        sampler.add_parameter(
            "phi_orb",
            pdf=_const_pdf(1.0 / (2.0 * np.pi)),
            cdf_inv=None,
            left_limit=0.0,
            right_limit=2.0 * np.pi,
            prior_pdf=_const_pdf(1.0 / (2.0 * np.pi)),
            adaptive_sampling=adaptive,
        )
        sampler.add_parameter(
            "inclination",
            pdf=_const_pdf(0.5),
            cdf_inv=None,
            left_limit=-1.0,
            right_limit=1.0,
            prior_pdf=_const_pdf(0.5),
            adaptive_sampling=adaptive,
        )
        sampler.add_parameter(
            "psi",
            pdf=_const_pdf(1.0 / np.pi),
            cdf_inv=None,
            left_limit=0.0,
            right_limit=np.pi,
            prior_pdf=_const_pdf(1.0 / np.pi),
            adaptive_sampling=adaptive,
        )

        uploaded = self._upload_packed_once(pk)
        offset = float(self._event_cfg["manual_logarithm_offset"])
        t_like_acc = [0.0]

        def like_fn(right_ascension, declination, phi_orb, inclination, psi):
            ra_c = cp.asarray(right_ascension, dtype=cp.float64)
            dec_c = cp.arcsin(cp.clip(cp.asarray(declination, dtype=cp.float64), -1.0, 1.0))
            phi_c = cp.asarray(phi_orb, dtype=cp.float64)
            incl_c = cp.arccos(cp.clip(cp.asarray(inclination, dtype=cp.float64), -1.0, 1.0))
            psi_c = cp.asarray(psi, dtype=cp.float64)
            n_ext = int(len(ra_c))
            out = cp.empty(n_ext, dtype=cp.float64)
            tl0 = time.monotonic()
            for s0 in range(0, n_ext, self._b_tile):
                s1 = min(s0 + self._b_tile, n_ext)
                out[s0:s1] = self._eval_uploaded_tile(
                    uploaded, ra_c[s0:s1], dec_c[s0:s1], phi_c[s0:s1], incl_c[s0:s1], psi_c[s0:s1]
                )
            cp.cuda.Stream.null.synchronize()
            t_like_acc[0] += time.monotonic() - tl0
            return out - offset

        n_chunk = min(int(self._event_cfg["n_chunk"]), n_tot)
        res = sampler.integrate_log(
            like_fn,
            "right_ascension",
            "declination",
            "phi_orb",
            "inclination",
            "psi",
            xpy=cp,
            n=n_chunk,
            nmax=n_tot,
            neff=float("inf"),
            tempering_exp=float(self._event_cfg["adapt_weight_exponent"]),
            enforce_bounds=True,
        )
        lnZ_offset = float(res[0])
        sigma = float(np.exp(float(res[1]) / 2.0 - lnZ_offset)) if np.isfinite(res[1]) and np.isfinite(lnZ_offset) else float("nan")
        neff = float(res[2])
        # AV already subtracted manual_logarithm_offset inside like_fn -> add back so caller subtracts consistently.
        return lnZ_offset + offset, sigma, neff, t_like_acc[0]

    @staticmethod
    def _parse_lease_rows_and_header(lease_meta: dict[str, Any]) -> tuple[list[tuple[float, ...]], str | None]:
        """Rows and header of the lease file ``lease_meta["lease"]`` (shared reader in base.py)."""
        rows, header_lines = lease_rows_from_meta(lease_meta)
        return rows, ("\n".join(header_lines) if header_lines else None)

    def prepare_lease(self, lease_meta: dict) -> None:
        if self._pool is None or self._event_cfg is None:
            raise RuntimeError("CupyNoLoop2DSkyBackend.initialize() must be called before prepare_lease()")
        self._cancel_requested = False
        self._pilot_cache.clear()
        self._row_idx_queue.clear()

        rows, header_str = self._parse_lease_rows_and_header(lease_meta or {})
        meta_hdr = parse_lease_header(header_str)
        self._lease_overrides = {
            k: meta_hdr[k]
            for k in ("approx", "ampO", "phaseO", "taper")
            if k in meta_hdr
        }

        if not rows:
            self._pool.cancel_lease()
            return

        self._pool.start_lease(rows, lease_overrides=self._lease_overrides)
        for idx, row in enumerate(rows):
            self._row_idx_queue.setdefault(row, deque()).append(idx)

        n_lead = len(rows)
        if self._sky_refit == "version":
            # The pilot runs on the lease's leading rows of its first key's version; a key of an
            # older version (a deferred one goes last) uses that version's proposal.
            vers = list(lease_meta.get("versions") or [lease_meta.get("version")] * len(rows))
            v0 = int(vers[0])
            n_lead = next((j for j, v in enumerate(vers) if int(v) != v0), len(vers))
            self._sky_version = None
            self._select_sky_version(v0)
        self._load_frozen_sky_proposal_if_present()
        if self._sky_version is not None and self._sky_prop is not None:
            self._sky_by_version[self._sky_version] = self._sky_prop
        if (
            self._sky_proposal_mode == "network-2d"
            and self._R_net_cp is not None
            and (self._sky_prop is None or not self._sky_prop.is_fitted)
        ):
            pilot_items = self._pilot_items(rows, n_lead, lease_meta)
            if not self._cancel_requested:
                self._fit_sky_proposal_from_pilot(pilot_items)
        if self._sky_proposal_mode == "network-2d" and not self._cancel_requested:
            self._require_2d_sky("prepare_lease")

    def _pilot_items(self, rows, n_lead: int, lease_meta: dict) -> list[tuple[tuple[float, ...], dict[str, Any]]]:
        """The pilot's points: the first keys of the pilot version's plan (see
        _sky_proposal.plan_pilot_rows), so every worker of a run fits the same proposal."""
        plan_rows: list[tuple[float, ...]] = []
        if self._run_dir:
            vers = list(lease_meta.get("versions") or [lease_meta.get("version")])
            if vers and vers[0] is not None:
                pv = pilot_version(str(self._run_dir), self._sky_refit, int(vers[0]))
                plan_rows = plan_pilot_rows(str(self._run_dir), pv, self._pilot["pilot_points"])

        def take(idx):
            packed_i, t_pre_i = self._pool.get_row(idx)
            self._row_idx_queue[tuple(rows[idx])].popleft()
            self._pilot_cache.setdefault(tuple(rows[idx]), deque()).append((packed_i, t_pre_i))
            return packed_i

        return pilot_items_for_lease(rows, n_lead, plan_rows, self._pilot["pilot_points"], take,
                                     lambda r: self._pool.precompute_one(r, lease_overrides=self._lease_overrides)[0],
                                     lambda: self._cancel_requested)

    def _sky_2d_ready(self) -> bool:
        return self._sky_prop is not None and self._sky_prop.is_fitted and self._R_net_cp is not None

    def _require_2d_sky(self, where: str) -> None:
        """Fail closed: under sky_proposal network-2d no row may be integrated with an isotropic sky."""
        if not self._sky_2d_ready():
            raise RuntimeError(
                f"CupyNoLoop2DSkyBackend.{where}: sky_proposal network-2d was requested but no 2D sky "
                f"proposal was fitted or loaded (network frame "
                f"{'present' if self._R_net_cp is not None else 'absent'}, artifact "
                f"{self._artifact_proposal_path()!r}) (fail-closed)"
            )

    def _fetch_packed(self, point_row: Sequence[float]) -> tuple[dict[str, Any], float]:
        row_key = tuple(float(x) for x in point_row)
        cached_q = self._pilot_cache.get(row_key)
        if cached_q:
            return cached_q.popleft()
        idx_q = self._row_idx_queue.get(row_key)
        if idx_q:
            idx = idx_q.popleft()
            return self._pool.get_row(idx)
        return self._pool.precompute_one(row_key, lease_overrides=self._lease_overrides)

    def integrate_point(
        self,
        point_row: list[float],
        key: tuple[int, int, int],
        key_seed: int,
        n_max_samples: int,
    ) -> dict:
        if self._pool is None or self._event_cfg is None or self._cp is None:
            raise RuntimeError("CupyNoLoop2DSkyBackend.initialize() must be called before integrate_point()")
        n_tot = int(n_max_samples)
        if n_tot <= 0:
            raise ValueError(f"n_max_samples must be positive, got {n_max_samples}")
        if self._cancel_requested:
            return _failed_row(point_row, n_tot, err="cancelled")

        if self._sky_proposal_mode == "network-2d":
            self._select_sky_version(int(key[0]))
            self._require_2d_sky("integrate_point")
        packed, t_pre = self._fetch_packed(point_row)
        if "_error" in packed:
            return _failed_row(point_row, n_tot, t_pre=t_pre, err=str(packed["_error"]))

        t0 = time.monotonic()
        extr = None
        if self._sky_proposal_mode == "none":
            lnZ_raw, sigma_val, neff_val, t_like = self._integrate_av_tiled(packed, key_seed, n_tot)
        else:
            ref = self._target_reference(int(key[0]))
            self._row_ref_raw = None if ref is None else ref + float(self._event_cfg["manual_logarithm_offset"])
            if ref is None and self._target_unref_floor and self._depth_rule_on():
                # No reference: the row is the fixed row cut at the first tile end past the floor.
                n_tot = min(n_tot, floor_ntotal(self._target_min_draws, self._b_tile))
            keep = self._keeps_extrinsic(int(key[0]))
            self._extr_slots = None
            self._extr_rng = np.random.default_rng([int(key_seed), _EXTR_STREAM]) if keep else None
            try:
                lnZ_raw, sigma_val, neff_val, t_like, n_tot = self._integrate_2d_sky_tiled(packed, key_seed, n_tot)
                if keep:
                    try:
                        extr = self._extrinsic_draws(self._row_uploaded)
                    except Exception as exc:        # the row stands; its draws are recorded as failed
                        extr = {"error": "%s: %s" % (type(exc).__name__, exc)}
            finally:
                self._extr_rng, self._row_uploaded = None, None
        self._cp.cuda.Stream.null.synchronize()
        t_int = float(time.monotonic() - t0)

        lnZ_val = float(lnZ_raw) - float(self._event_cfg["manual_logarithm_offset"])
        if not (np.isfinite(lnZ_val) and np.isfinite(sigma_val) and np.isfinite(neff_val)):
            return _failed_row(point_row, n_tot, t_pre=t_pre, t_int=t_int, t_like=t_like, err="non-finite integral result")

        out = {
            "status": "OK",
            "lnL": lnZ_val,
            "sigma": float(sigma_val),
            "effsamp": float(neff_val),
            "ntotal": n_tot,
            "point": [float(x) for x in point_row],
            "sky": getattr(self._sky_prop, "source_sha16", None) if self._sky_proposal_mode == "network-2d" else None,
            "target_ref": self._target_reference(int(key[0])) if self._sky_proposal_mode == "network-2d" else None,
            "t_pre": float(t_pre),
            "t_int": t_int,
            "t_like": float(t_like),
        }
        if extr is not None:
            out["extrinsic"] = dict(extr, tref=float(self._tref))
        return out

    def _depth_rule_on(self) -> bool:
        return self._target_sigma is not None and self._target_depth is not None and bool(self._run_dir)

    def _target_reference(self, version: int) -> float | None:
        """The depth rule's reference for rows of ``version`` (None: no depth rule, or no OK rows
        before ``version``), read once per version from the run's shards (target_reference)."""
        if not self._depth_rule_on():
            return None
        if version not in self._target_refs:
            self._target_refs[version] = target_reference(str(self._run_dir), version)
        return self._target_refs[version]

    def notify_cancel(self) -> None:
        self._cancel_requested = True

    def on_cancel(self) -> None:
        self._cancel_requested = True
        self._pilot_cache.clear()
        self._row_idx_queue.clear()
        if self._pool is not None:
            self._pool.cancel_lease()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pilot_cache.clear()
        self._row_idx_queue.clear()
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._cp is not None:
            try:
                self._cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        self._sky_cp_cache = None
        self._distmarg_fn = None
        self._tvals_cp = None
