"""Helpers for matching bilby-pipe calibration conventions."""


def correction_type_for_ifo(setting, ifo_name, parse_dict=None):
    """Resolve bilby-pipe's calibration correction type for one detector."""
    if setting is None or setting == "None":
        return "template" if ifo_name == "V1" else "data"

    if isinstance(setting, str):
        if setting in ("data", "template"):
            return setting
        if parse_dict is None:
            raise ValueError("parse_dict is required for detector-specific settings")
        setting = parse_dict(setting)

    try:
        correction_type = setting[ifo_name]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"No calibration correction type specified for {ifo_name}"
        ) from exc
    if correction_type not in ("data", "template"):
        raise ValueError(
            f"Invalid calibration correction type for {ifo_name}: {correction_type}"
        )
    return correction_type


def _widths(value):
    import json
    import math

    if value is None or value == "None":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            # Bilby Pipe also accepts unquoted detector names.
            from bilby_pipe.utils import BilbyPipeError, convert_string_to_dict
            try:
                value = convert_string_to_dict(value)
            except BilbyPipeError as exc:
                raise ValueError("Invalid calibration widths") from exc
    if not isinstance(value, dict):
        raise ValueError("Expected per-detector calibration widths")
    return {ifo: width for ifo, width in value.items()
            if type(width) in (int, float) and math.isfinite(width) and width > 0}


def constant_calibration_detectors(text):
    """Detectors with both positive, finite Rimsky uncertainty settings."""
    import re

    def detectors(kind):
        key = f"spline-calibration-{kind}-uncertainty-dict"
        values = re.findall(rf"(?im)^[ \t]*{key}[ \t]*=[ \t]*(.*)$", text)
        value, = values or [None]
        return _widths(value).keys()

    return detectors("amplitude") & detectors("phase")


def dump_spline_priors(data, ifo):
    """Validate and select this detector's saved constant-uncertainty spline."""
    from bilby.core.prior import DeltaFunction, Gaussian
    import numpy as np

    settings = data.meta_data["command_line_args"]
    nodes = getattr(ifo.calibration_model, "n_points", 0)
    saved = getattr(data, "priors_dict", None)
    if not nodes or not saved:
        raise ValueError(f"Missing Bilby spline priors for {ifo.name}")
    selected = {}
    for kind in ("amplitude", "phase", "frequency"):
        if kind == "frequency":
            values = np.geomspace(ifo.minimum_frequency, ifo.maximum_frequency, nodes)
        else:
            widths = _widths(settings.get(f"spline_calibration_{kind}_uncertainty_dict"))
            if ifo.name not in widths:
                raise ValueError(f"Missing {kind} uncertainty for {ifo.name}")
            values = [widths[ifo.name]] * nodes
        for i, value in enumerate(values):
            key = f"recalib_{ifo.name}_{kind}_{i}"
            prior = saved.get(key)
            if kind == "frequency":
                valid = isinstance(prior, DeltaFunction) and np.isclose(prior.peak, value, rtol=1e-10, atol=0)
            else:
                valid = isinstance(prior, Gaussian) and prior.mu == 0 and prior.sigma == value
            if not valid:
                raise ValueError(f"Missing or inconsistent Bilby spline prior: {key}")
            selected[key] = prior
    return selected


def rift_log_prior(p, ps):
    """Recognize fixed-intrinsic ILE export placeholders before batch slicing."""
    import numpy as np

    if not np.any(p) and not np.any(ps):
        return None
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Expected positive prior densities or paired ILE placeholders")
    return np.log(p)
