"""Pure-CPU ILE config parsing and bounded ``spawn`` precompute worker pool.

This module MUST NOT import ``cupy`` or ``jax``.  Every worker initializes in a
fresh ``spawn`` subprocess with ``CUDA_VISIBLE_DEVICES=""`` and single-threaded
BLAS/OMP so CPU LAL precomputation never contends with or touches the GPU stack.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import multiprocessing as mp
import os
import shlex
import signal
import sys
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

TIME_INTERP_CHOICES = ("nearest", "cubic", "sinc")
TIME_INTERP_DEFAULT = "sinc"
Q_TIME_PREGRID_CHOICES = (1, 2, 4, 8)
_TI_LEGACY_TRUTHY = ("1", "true", "t", "yes", "y", "on")
_TI_LEGACY_FALSY = ("0", "false", "f", "no", "n", "off", "none")
_META_MAGIC = "RIFT_HYPERPIPELINE_META"

# Worker-local state inside each spawned CPU process.
_W_CFG: dict[str, Any] | None = None
_W_DATA: dict[str, Any] | None = None
_W_PSD: dict[str, Any] | None = None
_W_DT: float | None = None
_W_DF: float | None = None
_W_FMAX: float | None = None


def _read_header_lines(lease_header: Any) -> list[str]:
    if lease_header is None:
        return []
    if isinstance(lease_header, os.PathLike):
        lease_header = os.fspath(lease_header)
    if isinstance(lease_header, str):
        if "\n" not in lease_header and os.path.isfile(lease_header):
            lines = []
            with open(lease_header, "r", encoding="utf-8") as fp:
                for raw in fp:
                    s = raw.strip()
                    if not s:
                        continue
                    if not s.startswith("#"):
                        break
                    lines.append(s)
            return lines
        return [ln.strip() for ln in lease_header.splitlines() if ln.strip()]
    return [str(ln).strip() for ln in lease_header if str(ln).strip()]


def _coerce_meta_value(name: str, text: str) -> Any:
    if name in ("ampO", "phaseO"):
        return int(text)
    if name in ("fmin", "fref"):
        return float(text)
    if name == "radec":
        return text.strip().lower() in ("1", "true", "yes")
    if name in ("taper", "approx"):
        try:
            return int(text)
        except ValueError:
            return text
    return text


def parse_lease_header(lease_header: Any) -> dict[str, Any]:
    """Parse ``# RIFT_HYPERPIPELINE_META ...`` fields from a lease header or grid file."""
    for raw in _read_header_lines(lease_header):
        if not raw.startswith("#"):
            break
        payload = raw.lstrip("#").strip()
        if not payload.startswith(_META_MAGIC):
            continue
        out: dict[str, Any] = {}
        for token in payload[len(_META_MAGIC):].split():
            key, sep, val = token.partition("=")
            if key and sep:
                out[key] = _coerce_meta_value(key, val)
        return out
    return {}


def _resolve_time_interp(raw_interp: str | None, q_factor: int) -> str:
    if q_factor not in Q_TIME_PREGRID_CHOICES:
        raise ValueError(
            f"--q-time-pregrid-factor must be one of {Q_TIME_PREGRID_CHOICES}, got {q_factor!r}"
        )
    if raw_interp is None:
        return "cubic" if q_factor > 1 else TIME_INTERP_DEFAULT
    val = str(raw_interp).strip().lower()
    if val in TIME_INTERP_CHOICES:
        resolved = val
    elif val in _TI_LEGACY_TRUTHY:
        resolved = "cubic"
    elif val in _TI_LEGACY_FALSY:
        resolved = "nearest"
    else:
        raise ValueError(
            f"--interpolate-time: unrecognised value {raw_interp!r}; expected nearest|cubic|sinc"
        )
    if q_factor > 1 and resolved != "cubic":
        raise ValueError(
            "--q-time-pregrid-factor >1 uses four-tap cubic interpolation; "
            "remove --interpolate-time or set it to cubic"
        )
    return resolved


def _parse_kv_pairs(items: Sequence[str] | None, flag_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"{flag_name} expects IFO=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _parse_dict_literal(raw: str | None, flag_name: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    val = ast.literal_eval(raw)
    if isinstance(val, str):
        val = ast.literal_eval(val)
    if not isinstance(val, dict):
        raise TypeError(f"{flag_name} must evaluate to a dict, got {type(val).__name__}")
    return dict(val)


def _normalize_tokens(ile_args: Sequence[str] | str) -> list[str]:
    tokens = shlex.split(ile_args) if isinstance(ile_args, str) else [str(t) for t in ile_args]
    if tokens and not tokens[0].startswith("-"):
        # Drop CEPP leading placeholder ("X") or ILE script path.
        tokens = tokens[1:]
    return tokens


def _ile_parser() -> argparse.ArgumentParser:
    """The ILE options the resident backends read."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=True)
    ap.add_argument("-c", "--cache-file", "--cache", dest="cache_file", default=None)
    ap.add_argument("-C", "--channel-name", dest="channel_names", action="append", default=[])
    ap.add_argument("-p", "--psd-file", dest="psd_files", action="append", default=[])
    ap.add_argument("--fmin-ifo", dest="fmin_ifo", action="append", default=[])
    ap.add_argument("--fmin-template", dest="fmin_template", type=float, default=40.0)
    ap.add_argument("--fmin-template-correct-for-lmax", action="store_true", default=False)
    ap.add_argument("-f", "--reference-freq", dest="reference_freq", type=float, default=100.0)
    ap.add_argument("-F", "--fmax", dest="fmax", type=float, default=None)
    ap.add_argument("--l-max", dest="l_max", type=int, default=2)
    ap.add_argument("--srate", dest="srate", type=int, default=16384)
    ap.add_argument("--srate-internal", dest="srate_internal", type=int, default=None)
    ap.add_argument("-s", "--data-start-time", dest="data_start_time", type=float, default=None)
    ap.add_argument("-e", "--data-end-time", dest="data_end_time", type=float, default=None)
    ap.add_argument("-t", "--event-time", dest="event_time", type=float, default=None)
    ap.add_argument("--data-integration-window-half", dest="data_integration_window_half", type=float, default=0.075)
    ap.add_argument("--internal-data-storage-window-half", dest="internal_data_storage_window_half", type=float, default=0.15)
    ap.add_argument("-w", "--window-shape", dest="window_shape", type=float, default=0.0)
    ap.add_argument("--psd-window-shape", dest="psd_window_shape", type=float, default=0.0)
    ap.add_argument("-i", "--inv-spec-trunc-time", dest="inv_spec_trunc_time", type=float, default=8.0)
    ap.add_argument("--d-min", dest="d_min", type=float, default=1.0)
    ap.add_argument("--d-max", dest="d_max", type=float, default=10000.0)
    ap.add_argument("--d-prior", dest="d_prior", default="Euclidean")
    ap.add_argument("-d", "--distance-marginalization", dest="distance_marginalization", action="store_true", default=False)
    ap.add_argument("-l", "--distance-marginalization-lookup-table", dest="distance_marginalization_lookup_table", default=None)
    ap.add_argument("--manual-logarithm-offset", dest="manual_logarithm_offset", type=float, default=0.0)
    ap.add_argument("-a", "--approximant", "--approx", dest="approx", default="TaylorT4")
    ap.add_argument("-A", "--amp-order", dest="amp_order", type=int, default=None)
    ap.add_argument("--internal-waveform-taper", dest="internal_waveform_taper", default=None)
    ap.add_argument("--internal-waveform-fd-L-frame", dest="fd_L_frame", action="store_true", default=False)
    ap.add_argument("--internal-waveform-fd-no-condition", dest="fd_no_condition", action="store_true", default=False)
    ap.add_argument("--internal-waveform-extra-lalsuite-args", dest="extra_lalsuite_args", default=None)
    ap.add_argument("--internal-waveform-extra-kwargs", dest="extra_kwargs", default=None)
    ap.add_argument("--internal-precompute-ignore-threshold", dest="ignore_threshold", type=float, default=None)
    ap.add_argument("--no-memory", dest="no_memory", action="store_true", default=False)
    ap.add_argument("--internal-use-gwpy", dest="use_gwpy", action="store_true", default=False)
    ap.add_argument("--interpolate-time", dest="interpolate_time", default=None)
    ap.add_argument("--q-time-pregrid-factor", dest="q_time_pregrid_factor", type=int, default=1)
    ap.add_argument("--adapt-weight-exponent", dest="adapt_weight_exponent", type=float, default=1.0)
    ap.add_argument("--adapt-floor-level", dest="adapt_floor_level", type=float, default=0.1)
    ap.add_argument("--no-adapt", dest="no_adapt", action="store_true", default=False)
    ap.add_argument("--force-adapt-all", dest="force_adapt_all", action="store_true", default=False)
    ap.add_argument("--n-chunk", dest="n_chunk", type=int, default=10000)
    ap.add_argument("--internal-sky-network-coordinates", dest="internal_sky_network_coordinates", action="store_true", default=False)
    ap.add_argument("--internal-sky-network-coordinates-raw", dest="internal_sky_network_coordinates_raw", action="store_true", default=False)
    ap.add_argument("--internal-rotate-phase", dest="internal_rotate_phase", action="store_true", default=False)
    ap.add_argument("--declination-cosine-sampler", dest="declination_cosine_sampler", action="store_true", default=False)
    ap.add_argument("--inclination-cosine-sampler", dest="inclination_cosine_sampler", action="store_true", default=False)
    ap.add_argument("--calibration-envelope-directory", dest="calibration_envelope_directory", default=None)
    ap.add_argument("--calibration-n-realizations", dest="calibration_n_realizations", type=int, default=100)
    ap.add_argument("--phase-marginalization", dest="phase_marginalization_flag", action="store_true", default=False)
    ap.add_argument("--rotation-slow", dest="rotation_slow", action="store_true", default=False)
    ap.add_argument("--freqresponse", dest="freqresponse", action="store_true", default=False)
    ap.add_argument("--use-gwsignal", dest="use_gwsignal", action="store_true", default=False)
    ap.add_argument("--internal-ile-inner-product", dest="inner_product", default="fd-diagonal")

    return ap


# ILE options a resident backend takes and does not use, because it replaces what they set:
# ILE's sampler and its stopping rule, its output, and the choice of GPU code path.  The
# resample rate and the export mode shape only ILE's exported time samples; a resident backend
# draws time from the band-limited reconstruction of ln L(t) at a resolution it derives from
# the peak width (RIFT.ledger.extrinsic.draw_time).  Any other option the parser does not
# know is refused, and so is any it reads but no backend applies (_PARSED_NOT_APPLIED).
ILE_OPTIONS_REPLACED = frozenset({
    "--time-marginalization", "--vectorized", "--gpu", "--force-xpy", "--force-gpu-only",
    "--n-max", "--n-eff", "--n-events-to-analyze", "--seed", "--output-file", "--sim-xml",
    "--event", "--verbose", "--srate-resample-time-marginalization", "--time-posterior-export",
    "--internal-make-empty-file",
})
ILE_OPTION_PREFIXES_REPLACED = ("--save-", "--sampler-", "--internal-sampler-", "--no-adapt", "--adapt-",
                                "--internal-ile-freezeADAPT", "--internal-ile-reset-adapt")

# Options the parser reads that change ln L in ILE but that the backends do not apply.
_PARSED_NOT_APPLIED = (
    ("freqresponse", "--freqresponse", lambda v: not v),
    ("use_gwsignal", "--use-gwsignal", lambda v: not v),
    ("rotation_slow", "--rotation-slow", lambda v: not v),
    ("fmin_template_correct_for_lmax", "--fmin-template-correct-for-lmax", lambda v: not v),
    ("inner_product", "--internal-ile-inner-product", lambda v: v == "fd-diagonal"),
)


def unapplied_ile_options(ile_args: Sequence[str] | str) -> list[str]:
    """Options in an ILE line that change ln L in ILE and that no resident backend applies.
    A backend run with them would differ from ILE and say nothing."""
    opts, unknown = _ile_parser().parse_known_args(_normalize_tokens(ile_args))
    out = {t.split("=", 1)[0] for t in unknown if t.startswith("--") and len(t) > 2}
    out = {n for n in out if n not in ILE_OPTIONS_REPLACED and not n.startswith(ILE_OPTION_PREFIXES_REPLACED)}
    cfg = vars(opts)
    out.update(flag for dest, flag, ok in _PARSED_NOT_APPLIED if not ok(cfg[dest]))
    return sorted(out)


def parse_ile_event_config(
    ile_args: Sequence[str] | str,
    lease_header: Any = None,
) -> dict[str, Any]:
    """Parse ILE CLI flags and optional ``RIFT_HYPERPIPELINE_META`` lease header.  Refuses
    the options of `unapplied_ile_options`."""
    tokens = _normalize_tokens(ile_args)
    unapplied = unapplied_ile_options(tokens)
    if unapplied:
        raise ValueError("the resident backends do not apply the ILE options %s; remove them from the "
                         "ILE line, or run without --resident-backend" % ", ".join(unapplied))
    ap = _ile_parser()
    opts, _unknown = ap.parse_known_args(tokens)
    if (opts.data_start_time is None) != (opts.data_end_time is None):
        raise ValueError("Both or neither of --data-start-time and --data-end-time must be given")

    q_factor = int(opts.q_time_pregrid_factor)
    time_interp = _resolve_time_interp(opts.interpolate_time, q_factor)

    calibration_flags = sorted({
        t.split("=", 1)[0]
        for t in tokens
        if t.startswith("--calibration")
    })
    n_cal = int(opts.calibration_n_realizations) if opts.calibration_envelope_directory else 1

    fmin_ifo = {
        ifo: float(val)
        for ifo, val in _parse_kv_pairs(opts.fmin_ifo, "--fmin-ifo").items()
    }
    channel_map = _parse_kv_pairs(opts.channel_names, "--channel-name")
    psd_map = _parse_kv_pairs(opts.psd_files, "--psd-file")

    extra_waveform_kwargs: dict[str, Any] = {"fd_alignment_postevent_time": 2}
    if opts.fd_L_frame:
        extra_waveform_kwargs["fd_L_frame"] = True
    if opts.fd_no_condition:
        extra_waveform_kwargs["no_condition"] = True
    if opts.extra_lalsuite_args:
        extra_waveform_kwargs["extra_waveform_args"] = _parse_dict_literal(
            opts.extra_lalsuite_args, "--internal-waveform-extra-lalsuite-args"
        )
    if opts.extra_kwargs:
        extra_waveform_kwargs.update(
            _parse_dict_literal(opts.extra_kwargs, "--internal-waveform-extra-kwargs")
        )

    meta = parse_lease_header(lease_header)
    ampO = meta.get("ampO", 0 if opts.amp_order is None else int(opts.amp_order))
    phaseO = meta.get("phaseO", 7)
    taper = meta.get("taper", opts.internal_waveform_taper if opts.internal_waveform_taper is not None else 0)
    approx = opts.approx
    if approx == "TaylorT4" and "approx" in meta:
        approx = meta["approx"]

    return {
        "cache_file": opts.cache_file,
        "channel_names": list(opts.channel_names),
        "channel_map": channel_map,
        "psd_files": list(opts.psd_files),
        "psd_map": psd_map,
        "fmin_ifo": fmin_ifo,
        "fmin_template": float(opts.fmin_template),
        "fmin_template_correct_for_lmax": bool(opts.fmin_template_correct_for_lmax),
        "reference_freq": float(opts.reference_freq),
        "fmax": None if opts.fmax is None else float(opts.fmax),
        "l_max": int(opts.l_max),
        "srate": int(opts.srate),
        "srate_internal": None if opts.srate_internal is None else int(opts.srate_internal),
        "data_start_time": None if opts.data_start_time is None else float(opts.data_start_time),
        "data_end_time": None if opts.data_end_time is None else float(opts.data_end_time),
        "event_time": None if opts.event_time is None else float(opts.event_time),
        "data_integration_window_half": float(opts.data_integration_window_half),
        "internal_data_storage_window_half": float(opts.internal_data_storage_window_half),
        "window_shape": float(opts.window_shape),
        "psd_window_shape": float(opts.psd_window_shape),
        "inv_spec_trunc_time": float(opts.inv_spec_trunc_time),
        "d_min": float(opts.d_min),
        "d_max": float(opts.d_max),
        "d_prior": str(opts.d_prior),
        "distance_marginalization": bool(opts.distance_marginalization),
        "distance_marginalization_lookup_table": opts.distance_marginalization_lookup_table,
        "manual_logarithm_offset": float(opts.manual_logarithm_offset),
        "approx": approx,
        "ampO": int(ampO),
        "phaseO": int(phaseO),
        "taper": taper,
        "fd_L_frame": bool(opts.fd_L_frame),
        "fd_no_condition": bool(opts.fd_no_condition),
        "extra_waveform_kwargs": extra_waveform_kwargs,
        "ignore_threshold": opts.ignore_threshold,
        "no_memory": bool(opts.no_memory),
        "use_gwpy": bool(opts.use_gwpy),
        "time_interp": time_interp,
        "q_time_pregrid_factor": q_factor,
        "adapt_weight_exponent": float(opts.adapt_weight_exponent),
        "adapt_floor_level": float(opts.adapt_floor_level),
        "no_adapt": bool(opts.no_adapt),
        "force_adapt_all": bool(opts.force_adapt_all),
        "n_chunk": int(opts.n_chunk),
        "internal_sky_network_coordinates": bool(opts.internal_sky_network_coordinates),
        "internal_sky_network_coordinates_raw": bool(opts.internal_sky_network_coordinates_raw),
        "internal_rotate_phase": bool(opts.internal_rotate_phase),
        "declination_cosine_sampler": bool(opts.declination_cosine_sampler),
        "inclination_cosine_sampler": bool(opts.inclination_cosine_sampler),
        "calibration_envelope_directory": opts.calibration_envelope_directory,
        "calibration_n_realizations": int(opts.calibration_n_realizations),
        "calibration_flags": calibration_flags,
        "n_cal": int(n_cal),
        "phase_marginalization_flag": bool(opts.phase_marginalization_flag),
        "rotation_slow": bool(opts.rotation_slow),
        "freqresponse": bool(opts.freqresponse),
        "use_gwsignal": bool(opts.use_gwsignal),
        "inner_product": str(opts.inner_product),
        "hyperpipeline_meta": meta,
    }


def _reflected_bandlimited_upsample_numpy(x: np.ndarray, factor: int) -> np.ndarray:
    """Pure-NumPy even-reflected FFT upsampling matching ``factored_likelihood.build_reflected_q_pregrid``."""
    factor = int(factor)
    arr = np.asarray(x, dtype=np.complex128)
    if factor == 1:
        return arr
    n = arr.shape[-1]
    reflected = np.concatenate((arr, np.flip(arr, axis=-1)), axis=-1)
    m = reflected.shape[-1]
    X = np.fft.fft(reflected, axis=-1)
    Xup = np.zeros(reflected.shape[:-1] + (m * factor,), dtype=np.complex128)
    n_pos = (m - 1) // 2
    Xup[..., :n_pos + 1] = X[..., :n_pos + 1]
    if m % 2 == 0:
        nyq = X[..., m // 2]
        Xup[..., m // 2] = 0.5 * nyq
        Xup[..., -(m // 2)] = 0.5 * nyq
        Xup[..., -n_pos:] = X[..., m // 2 + 1:]
    else:
        Xup[..., -n_pos:] = X[..., n_pos + 1:]
    dense = np.fft.ifft(Xup, axis=-1) * factor
    out = np.array(dense[..., :(n - 1) * factor + 1], copy=True)
    scale = float(np.max(np.abs(arr))) if arr.size else 0.0
    mismatch = float(np.max(np.abs(out[..., ::factor] - arr))) if arr.size else 0.0
    rel = mismatch / scale if scale else mismatch
    if not np.isfinite(rel) or rel > 5e-12:
        raise RuntimeError(f"Q pregrid round-trip failed: {rel:.3g}")
    return out


def _set_cpu_worker_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["RIFT_PRECOMPUTE_BATCHED_CROSSTERMS"] = "1"
    os.environ["RIFT_NO_GWSIGNAL"] = "True"
    # Guarantee CPU workers never load GPU runtimes: `import cupy` / `import jax` raise
    # ImportError.  A None placeholder in sys.modules would crash scipy's array-API
    # probes.  No fail-closed check here: the old placeholders did not check either.
    from RIFT.ledger.backends.base import block_gpu_stacks

    block_gpu_stacks("none", fail_if_loaded=False)


def _worker_init(event_cfg: dict[str, Any]) -> None:
    _set_cpu_worker_env()
    global _W_CFG, _W_DATA, _W_PSD, _W_DT, _W_DF, _W_FMAX
    _W_CFG = dict(event_cfg)

    cache_file = event_cfg.get("cache_file")
    if not cache_file or not event_cfg.get("channel_names") or not event_cfg.get("psd_files"):
        return

    import lal
    import RIFT.lalsimutils as lalsimutils

    deltaT = 1.0 / float(event_cfg["srate"])
    deltaT_internal = (
        1.0 / float(event_cfg["srate_internal"])
        if event_cfg.get("srate_internal") is not None
        else None
    )
    start_time = event_cfg.get("data_start_time")
    end_time = event_cfg.get("data_end_time")
    if start_time is None or end_time is None:
        raise ValueError("SpawnPrecomputePool requires explicit data_start_time and data_end_time")

    window_shape = float(event_cfg["window_shape"])
    psd_window_shape = float(event_cfg["psd_window_shape"])
    fmin_ifo = dict(event_cfg.get("fmin_ifo") or {})
    use_gwpy = bool(event_cfg.get("use_gwpy", False))

    data_dict: dict[str, Any] = {}
    for inst, chan in event_cfg["channel_map"].items():
        data_dict[inst] = lalsimutils.frame_data_to_non_herm_hoff(
            cache_file,
            f"{inst}:{chan}",
            start=float(start_time),
            stop=float(end_time),
            window_shape=window_shape,
            deltaT=deltaT,
            deltaT_internal=deltaT_internal,
            use_gwpy=use_gwpy,
        )

    psd_dict: dict[str, Any] = {}
    fmax_eff = event_cfg.get("fmax")
    for inst, psdf in event_cfg["psd_map"].items():
        psd = lalsimutils.get_psd_series_from_xmldoc(psdf, inst)
        deltaF = data_dict[inst].deltaF
        psd = lalsimutils.resample_psd_series(psd, deltaF)
        # Match integrate_likelihood_extrinsic_batchmode:2034-2051 identically.
        if psd_window_shape > 0 or window_shape > 0:
            window_fac_psd = lalsimutils.psd_windowing_factor(psd_window_shape, len(psd.data.data))
            window_fac_data = lalsimutils.psd_windowing_factor(window_shape, len(data_dict[inst].data.data))
            psd.data.data *= window_fac_data / window_fac_psd
        if inst in fmin_ifo:
            if isinstance(psd, lal.REAL8FrequencySeries):
                psd_fvals = psd.f0 + deltaF * np.arange(psd.data.length)
                psd.data.data[psd_fvals < fmin_ifo[inst]] = 0
            else:
                raise RuntimeError(f"Unexpected PSD series type for {inst}: {type(psd)}")
        assert psd.deltaF == deltaF
        fmax_psd = float(psd.f0 + deltaF * (psd.data.length - 1))
        if event_cfg.get("fmax") is not None:
            assert float(event_cfg["fmax"]) <= fmax_psd
            fmax_eff = min(float(event_cfg["fmax"]), fmax_psd)
        else:
            fmax_eff = fmax_psd
        psd_dict[inst] = psd

    if sorted(psd_dict) != sorted(data_dict):
        raise ValueError(
            f"Detector mismatch between channels ({sorted(data_dict)}) and PSDs ({sorted(psd_dict)})"
        )

    first_det = next(iter(data_dict))
    deltaF = float(data_dict[first_det].deltaF)
    _W_DATA = data_dict
    _W_PSD = psd_dict
    _W_DF = deltaF
    _W_DT = 1.0 / (data_dict[first_det].data.length * deltaF)
    _W_FMAX = float(fmax_eff) if fmax_eff is not None else float(0.5 / _W_DT)


def _worker_ping(_idx: int) -> bool:
    return _W_DATA is not None and _W_PSD is not None


def _resolve_taper(taper_val: Any, lalsim_mod) -> int:
    if isinstance(taper_val, (int, np.integer)):
        return int(taper_val)
    if isinstance(taper_val, str) and hasattr(lalsim_mod, taper_val):
        return int(getattr(lalsim_mod, taper_val))
    return int(lalsim_mod.SIM_INSPIRAL_TAPER_NONE)


def _resolve_approx(approx_val: Any, lalsim_mod) -> int:
    if isinstance(approx_val, (int, np.integer)):
        return int(approx_val)
    return int(lalsim_mod.GetApproximantFromString(str(approx_val)))


def _make_waveform_params(row: Sequence[float], cfg: dict[str, Any], deltaT: float, deltaF: float):
    import lal
    import lalsimulation as lalsim
    import RIFT.lalsimutils as lalsimutils
    import RIFT.likelihood.factored_likelihood as fl

    vals = [float(x) for x in row]
    if len(vals) not in (8, 10):
        raise ValueError(f"expected 8 or 10 intrinsic grid columns, got {len(vals)}")
    m1, m2, s1x, s1y, s1z, s2x, s2y, s2z = vals[:8]
    P = lalsimutils.ChooseWaveformParams()
    P.m1 = m1 * lal.MSUN_SI
    P.m2 = m2 * lal.MSUN_SI
    P.s1x, P.s1y, P.s1z = s1x, s1y, s1z
    P.s2x, P.s2y, P.s2z = s2x, s2y, s2z
    if len(vals) == 10:
        P.lambda1, P.lambda2 = vals[8], vals[9]
    P.approx = _resolve_approx(cfg["approx"], lalsim)
    P.ampO = int(cfg["ampO"])
    P.phaseO = int(cfg["phaseO"])
    P.taper = _resolve_taper(cfg["taper"], lalsim)
    P.fmin = float(cfg["fmin_template"])
    P.fref = float(cfg["reference_freq"])
    P.fmax = 0.0
    P.deltaT = float(deltaT)
    P.deltaF = float(deltaF)
    P.radec = False
    P.tref = float(cfg["event_time"])
    P.dist = float(fl.distMpcRef) * 1.0e6 * lal.PC_SI
    P.phiref = 0.0
    P.psi = 0.0
    P.incl = 0.0
    P.theta = 0.0
    P.phi = 0.0
    return P


def _worker_precompute_row(args: tuple[Sequence[float], dict[str, Any]]) -> tuple[dict[str, Any], float]:
    import RIFT.likelihood.factored_likelihood as fl

    row, lease_overrides = args
    if _W_CFG is None or _W_DATA is None or _W_PSD is None:
        raise RuntimeError("CPU precompute worker was not initialized with frame/PSD data")

    cfg = _W_CFG
    if lease_overrides:
        cfg = dict(_W_CFG)
        cfg.update(lease_overrides)

    t0 = time.monotonic()
    try:
        P = _make_waveform_params(row, cfg, _W_DT, _W_DF)
        T_spec = float(cfg["inv_spec_trunc_time"])
        inv_spec_trunc_Q = T_spec != 0.0
        rholms_intp, cross_terms, cross_terms_V, rholms, guess_snr, _ = fl.PrecomputeLikelihoodTerms(
            float(cfg["event_time"]),
            float(cfg["internal_data_storage_window_half"]),
            P,
            _W_DATA,
            _W_PSD,
            int(cfg["l_max"]),
            float(_W_FMAX),
            False,
            inv_spec_trunc_Q,
            T_spec,
            verbose=False,
            quiet=True,
            skip_interpolation=True,
            ignore_threshold=cfg.get("ignore_threshold"),
            # ILE's default is False; PrecomputeLikelihoodTerms' own default, True, drops the
            # m = 0 modes of aligned-spin points.
            no_memory=bool(cfg.get("no_memory", False)),
            extra_waveform_kwargs=dict(cfg.get("extra_waveform_kwargs") or {}),
        )
        if guess_snr is not None and not np.isfinite(float(guess_snr)):
            return {"_error": "NONFINITE SNR guess in PrecomputeLikelihoodTerms"}, float(time.monotonic() - t0)

        q_factor = int(cfg.get("q_time_pregrid_factor", 1))
        packed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, list[tuple[int, int]]]] = {}
        for det in _W_DATA:
            lk, _, _, u, v, rh, _, ep = fl.PackLikelihoodDataStructuresAsArrays(
                list(rholms[det].keys()),
                rholms_intp[det],
                rholms[det],
                cross_terms[det],
                cross_terms_V[det],
            )
            rh_arr = np.asarray(rh, dtype=np.complex128)
            if q_factor > 1:
                rh_arr, _ = fl.build_reflected_q_pregrid(rh_arr, factor=q_factor, xpy=np)
            q_t = np.ascontiguousarray(rh_arr.T, dtype=np.complex128)
            u_arr = np.ascontiguousarray(u, dtype=np.complex128)
            v_arr = np.ascontiguousarray(v, dtype=np.complex128)
            if not (np.all(np.isfinite(q_t)) and np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr))):
                return {"_error": f"Non-finite Q/U/V arrays for detector {det}"}, float(time.monotonic() - t0)
            lms = [tuple(int(x) for x in pair) for pair in lk]
            packed[det] = (q_t, u_arr, v_arr, float(ep), lms)
        return packed, float(time.monotonic() - t0)
    except Exception as exc:
        return {"_error": f"{type(exc).__name__}: {str(exc)[:200]}"}, float(time.monotonic() - t0)


class SpawnPrecomputePool:
    """Bounded-prefetch ``spawn`` ProcessPoolExecutor for CPU LAL precompute."""

    def __init__(
        self,
        event_cfg: dict[str, Any],
        n_workers: int | None = None,
        worker_init_fn: Callable[[dict[str, Any]], None] | None = None,
        worker_fn: Callable[[tuple[Sequence[float], dict[str, Any]]], tuple[dict[str, Any], float]] | None = None,
    ) -> None:
        self.event_cfg = dict(event_cfg)
        if n_workers is None:
            env_val = os.environ.get("RIFT_RESIDENT_PRECOMPUTE_WORKERS")
            default_n = min(4, max(1, os.cpu_count() or 1))
            n_workers = int(env_val) if env_val else default_n
        self.n_workers = max(1, int(n_workers))
        self._max_inflight = 2 * self.n_workers
        self._worker_fn = worker_fn or _worker_precompute_row
        init_fn = worker_init_fn or _worker_init

        mp_ctx = mp.get_context("spawn")
        self._executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=self.n_workers,
            mp_context=mp_ctx,
            initializer=init_fn,
            initargs=(self.event_cfg,),
        )
        self._lock = threading.Lock()
        self._rows: list[tuple[float, ...]] = []
        self._lease_overrides: dict[str, Any] = {}
        self._futures: dict[int, concurrent.futures.Future] = {}
        self._submitted: set[int] = set()
        self._next_submit = 0
        self._closed = False

        # Eagerly spawn workers and validate frame/PSD loading before parent initializes CUDA/JAX/CuPy.
        if worker_init_fn is None and self.event_cfg.get("cache_file"):
            pings = [self._executor.submit(_worker_ping, k) for k in range(self.n_workers)]
            for fut in pings:
                if not fut.result():
                    raise RuntimeError("CPU precompute worker failed to initialize frame/PSD data")

    def _fill_prefetch_locked(self) -> None:
        while len(self._futures) < self._max_inflight and self._next_submit < len(self._rows):
            idx = self._next_submit
            self._next_submit += 1
            if idx in self._submitted:
                continue
            self._submitted.add(idx)
            self._futures[idx] = self._executor.submit(
                self._worker_fn, (self._rows[idx], self._lease_overrides)
            )

    def start_lease(self, rows: Sequence[Sequence[float]], lease_overrides: dict[str, Any] | None = None) -> None:
        """Reset prefetch state for ``rows`` and submit up to ``2 * n_workers`` in-flight rows."""
        self.cancel_lease()
        with self._lock:
            if self._closed:
                raise RuntimeError("SpawnPrecomputePool is closed")
            self._rows = [tuple(float(x) for x in r) for r in rows]
            self._lease_overrides = dict(lease_overrides or {})
            self._futures = {}
            self._submitted = set()
            self._next_submit = 0
            self._fill_prefetch_locked()

    def get_row(self, idx: int) -> tuple[dict[str, Any], float]:
        """Return precomputed ``(packed_dict, t_pre)`` for ``idx`` and submit the next row."""
        idx = int(idx)
        with self._lock:
            if self._closed:
                raise RuntimeError("SpawnPrecomputePool is closed")
            if idx < 0 or idx >= len(self._rows):
                raise IndexError(f"Lease row index {idx} out of range [0, {len(self._rows)})")
            fut = self._futures.pop(idx, None)
            if fut is None:
                if idx in self._submitted:
                    raise RuntimeError(f"Lease row {idx} was already retrieved")
                self._submitted.add(idx)
                fut = self._executor.submit(self._worker_fn, (self._rows[idx], self._lease_overrides))
            self._fill_prefetch_locked()

        res = fut.result()
        with self._lock:
            if not self._closed:
                self._fill_prefetch_locked()
        return res

    def precompute_one(self, row: Sequence[float], lease_overrides: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        """Evaluate one intrinsic point directly through the CPU pool."""
        with self._lock:
            if self._closed:
                raise RuntimeError("SpawnPrecomputePool is closed")
            fut = self._executor.submit(
                self._worker_fn, (tuple(float(x) for x in row), dict(lease_overrides or {}))
            )
        return fut.result()

    def inflight_count(self) -> int:
        with self._lock:
            return len(self._futures)

    def cancel_lease(self) -> None:
        """Cancel queued futures and drain any already-running futures cleanly."""
        with self._lock:
            self._next_submit = len(self._rows)
            pending = list(self._futures.values())
            self._futures.clear()
            self._rows = []
            self._submitted.clear()
        running = [fut for fut in pending if not fut.cancel()]
        if running:
            concurrent.futures.wait(running, timeout=5.0)

    def close(self, timeout: float = 5.0) -> None:
        """Shut down the process pool cleanly, terminating/killing stragglers if needed."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._next_submit = len(self._rows)
            pending = list(self._futures.values())
            self._futures.clear()
            self._rows = []
            self._submitted.clear()
        for fut in pending:
            fut.cancel()

        procs = list((getattr(self._executor, "_processes", None) or {}).values())

        def _do_shutdown() -> None:
            try:
                self._executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass

        t = threading.Thread(target=_do_shutdown, daemon=True)
        t.start()
        t.join(timeout=max(0.1, float(timeout)))
        if t.is_alive():
            for p in procs:
                if p.pid is not None:
                    try:
                        os.kill(p.pid, signal.SIGTERM)
                    except OSError:
                        pass
            t.join(timeout=1.0)
            if t.is_alive():
                for p in procs:
                    if p.pid is not None:
                        try:
                            os.kill(p.pid, signal.SIGKILL)
                        except OSError:
                            pass
                t.join(timeout=1.0)
