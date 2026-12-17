"""Adaptive importance sampling for the Bilby-based calibration postprocessor."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager

import numpy as np
from scipy.special import logsumexp

from RIFT.calmarg import adaptive


PRIOR_FRACTION = 0.10
SCHEMA_VERSION = 1


def sha256_file(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_from_pilot(nodes, log_likelihoods, prior_sigma):
    """Fit equal-weight pooled row responsibilities, tempered for the pilot only."""
    row_norm = logsumexp(log_likelihoods, axis=1, keepdims=True)
    if not np.all(np.isfinite(row_norm)):
        raise ValueError("A calibration pilot source row has no finite likelihood integral")
    pooled = logsumexp(log_likelihoods - row_norm, axis=0)

    # Exact zeros cannot contribute to a Gaussian fit. Exclude them before
    # tempering to avoid 0 * -inf at the lower end of the search.
    supported = np.isfinite(pooled)
    nodes, pooled = nodes[supported], pooled[supported]
    beta = adaptive.tempering_beta(pooled, 0.30)
    mean, cov = adaptive.fit_proposal(nodes, pooled, beta, prior_sigma=prior_sigma)
    return mean, cov, beta


def draw_mixture(rng, count, prior_mean, prior_sigma, mean, cov):
    """Draw joint network curves and evaluate the *full mixture* at every draw."""
    nodes = rng.multivariate_normal(mean, cov, size=count)
    from_prior = rng.random(count) < PRIOR_FRACTION
    nodes[from_prior] = rng.normal(prior_mean, prior_sigma, size=(from_prior.sum(), len(mean)))
    log_p = adaptive.log_prior(nodes, prior_mean, prior_sigma)
    log_fit = adaptive._mvn_logpdf(nodes, mean, cov)
    log_q = np.logaddexp(np.log(PRIOR_FRACTION) + log_p,
                        np.log1p(-PRIOR_FRACTION) + log_fit)
    return nodes, log_p - log_q


def curve_statistics(log_likelihood, log_prior_over_proposal):
    terms = log_likelihood + log_prior_over_proposal
    normalizer = logsumexp(terms)
    if not np.isfinite(normalizer):
        raise ValueError("No finite calibration integral for this source row")
    responsibilities = np.exp(terms - normalizer)
    return (normalizer - np.log(len(terms)), 1 / np.sum(responsibilities**2),
            np.max(responsibilities), responsibilities)


def bilby_prior_parameters(priors):
    """Represent the native Bilby envelope prior including fixed spline nodes."""
    from bilby.core.prior import DeltaFunction, Gaussian

    names, mean, sigma, fixed = [], [], [], {}
    for key, prior in sorted(priors.items()):
        if not key.startswith("recalib_"):
            continue
        if isinstance(prior, DeltaFunction) and np.isfinite(prior.peak):
            fixed[key] = float(prior.peak)
        elif (isinstance(prior, Gaussian)
              and prior.minimum == -np.inf and prior.maximum == np.inf
              and np.isfinite(prior.mu) and np.isfinite(prior.sigma) and prior.sigma > 0):
            names.append(key)
            mean.append(prior.mu)
            sigma.append(prior.sigma)
        else:
            raise ValueError(f"Adaptive calibration requires Gaussian or fixed spline parameters: {key}")
    if not names:
        raise ValueError("Adaptive calibration requires at least one variable spline parameter")
    return np.asarray(names), np.asarray(mean), np.asarray(sigma), fixed


def bilby_likelihood_factory(original, ifos, waveform_generator, priors):
    """Construct native Bilby likelihoods with in-memory spline banks."""
    import bilby
    import pandas as pd
    from bilby.gw.detector import calibration
    from copy import copy

    class InMemoryCalibrationLikelihood(bilby.gw.GravitationalWaveTransient):
        def _setup_calibration_marginalization(self, tables, priors=None):
            self.calibration_parameter_draws = tables
            self.calibration_draws = {}
            self.calibration_abs_draws = {}
            for ifo in self.interferometers:
                frequency = ifo.frequency_array[ifo.frequency_mask]
                curves = np.asarray(calibration.curves_from_spline_and_prior(
                    tables[ifo.name], ifo.name, ifo.calibration_model.n_points,
                    frequency, self.number_of_response_curves))
                self.calibration_draws[ifo.name] = curves
                self.calibration_abs_draws[ifo.name] = np.abs(curves)**2
                # Bilby's bank likelihood applies each response itself.
                ifo.calibration_model = calibration.Recalibrate()

    models = {ifo.name: ifo.calibration_model for ifo in ifos}

    def make(nodes, names, fixed):
        tables = {}
        for ifo in ifos:
            ifo.calibration_model = models[ifo.name]
            prefix = f"recalib_{ifo.name}_"
            parameters = {name: nodes[:, i] for i, name in enumerate(names)
                          if name.startswith(prefix)}
            parameters.update({name: value for name, value in fixed.items()
                               if name.startswith(prefix)})
            tables[ifo.name] = pd.DataFrame(parameters, index=np.arange(len(nodes)))
        return InMemoryCalibrationLikelihood(
            interferometers=ifos, waveform_generator=copy(waveform_generator),
            number_of_response_curves=len(nodes), calibration_marginalization=True,
            priors=priors.copy(), time_marginalization=original.time_marginalization,
            phase_marginalization=original.phase_marginalization,
            calibration_lookup_table=tables)

    return make


def call_bilby(likelihood, method, parameters):
    """Support Bilby releases before and after explicit likelihood parameters."""
    if "parameters" in inspect.signature(method).parameters:
        return method(parameters=parameters)
    likelihood.parameters = parameters
    return method()


def per_curve_log_likelihood(likelihood, parameters):
    return call_bilby(likelihood, likelihood.get_calibration_log_likelihoods, parameters.copy())


def evaluate_batch(samples, original, make_bank, prior, *, seed, first,
                   pilot_points, pilot_curves, evaluation_curves, draw_calibration):
    names, prior_mean, prior_sigma, fixed = prior
    pilot_seed, evaluation_seed, cal_seed = np.random.SeedSequence([seed, first]).spawn(3)
    # Keep fitting rows fixed when varying the Monte Carlo seed.
    select_rng = np.random.default_rng(first)
    pilot_rng = np.random.default_rng(pilot_seed)
    eval_rng = np.random.default_rng(evaluation_seed)
    cal_rng = np.random.default_rng(cal_seed)
    training = np.sort(select_rng.choice(len(samples), size=min(pilot_points, len(samples)),
                                         replace=False))

    pilot_nodes = pilot_rng.normal(prior_mean, prior_sigma, size=(pilot_curves, len(names)))
    pilot = make_bank(pilot_nodes, names, fixed)
    pilot_ll = np.stack([per_curve_log_likelihood(pilot, samples[i]) for i in training])
    del pilot
    mean, cov, beta = fit_from_pilot(pilot_nodes, pilot_ll, prior_sigma)
    nodes, log_ratio = draw_mixture(eval_rng, evaluation_curves, prior_mean, prior_sigma, mean, cov)
    bank = make_bank(nodes, names, fixed)

    stats = np.empty((len(samples), 3))
    chosen = []
    for i, sample in enumerate(samples):
        log_likelihood = per_curve_log_likelihood(bank, sample)
        marginalized, ess, largest, responsibilities = curve_statistics(log_likelihood, log_ratio)
        fixed_response = call_bilby(original, original.log_likelihood_ratio, sample.copy())
        stats[i] = marginalized - fixed_response, ess, largest
        if draw_calibration:
            chosen.append(cal_rng.choice(evaluation_curves, p=responsibilities))

    return dict(log_weights=stats[:, 0], inner_ess=stats[:, 1], largest_curve_share=stats[:, 2],
                training_rows=training + first, evaluation_spawn_key=evaluation_seed.spawn_key,
                names=names, prior_mean=prior_mean, prior_sigma=prior_sigma,
                fixed=json.dumps(fixed, sort_keys=True), mean=mean, cov=cov, beta=beta,
                prior_fraction=PRIOR_FRACTION,
                evaluation_nodes_sha256=hashlib.sha256(nodes.tobytes()).hexdigest(),
                selected_nodes=nodes[chosen] if draw_calibration else np.empty((0, len(names))))


@contextmanager
def atomic_output(path, mode):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode=mode, delete=False) as stream:
        try:
            yield stream
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def write_batch(path, identity, first, payload):
    """Commit weights, diagnostics and their provenance in one atomic rename."""
    with atomic_output(path, "wb") as stream:
        np.savez_compressed(stream, identity=json.dumps(identity, sort_keys=True),
                            first=first, **payload)


def load_batches(directory, sample_path, total, expected_count):
    """Read a complete ordered prefix, sharing one input and configuration identity."""
    values, calibrations = [], []
    first = 0
    identity = None
    expected_end = min(total, expected_count) if expected_count is not None else total
    posterior_sha = sha256_file(sample_path)
    paths = sorted(Path(directory).glob("adaptive_s*.npz"),
                   key=lambda path: int(path.stem.removeprefix("adaptive_s")))
    for path in paths:
        with np.load(path, allow_pickle=False) as batch:
            config = json.loads(batch["identity"].item())
            if config["schema"] != SCHEMA_VERSION or config["posterior_sha256"] != posterior_sha:
                raise ValueError(f"Adaptive calibration input or schema mismatch in {path}")
            if identity is None:
                identity = config
            if config != identity:
                raise ValueError(f"Incompatible adaptive calibration batch configuration in {path}")
            weights = batch["log_weights"]
            if (int(batch["first"]) != first or path.name != f"adaptive_s{first}.npz"
                    or weights.ndim != 1 or not len(weights) or first + len(weights) > expected_end
                    or not np.all(np.isfinite(weights))):
                raise ValueError(f"Invalid or noncontiguous adaptive calibration batch {path}")
            values.append(weights)
            if config["options"]["dump_cal_realization"]:
                calibrations.append(calibration_columns(batch, len(weights)))
            first += len(weights)
    if not values or first != expected_end:
        raise ValueError(f"Adaptive calibration weights cover {first} of {expected_end} source rows")
    return np.concatenate(values), calibrations, identity["options"]["adaptive_calibration_seed"]


def calibration_columns(payload, count):
    import pandas as pd

    selected = payload["selected_nodes"]
    names = payload["names"]
    if selected.shape != (count, len(names)):
        raise ValueError("Missing selected calibration curves")
    frame = pd.DataFrame(selected, columns=names)
    return frame.assign(**json.loads(payload["fixed"].item() if isinstance(payload["fixed"], np.ndarray)
                                     else payload["fixed"]))


def normalized_source_weights(log_weights):
    if not np.all(np.isfinite(log_weights)):
        raise ValueError("Adaptive calibration source weights must be finite")
    relative = np.exp(log_weights - np.max(log_weights))
    probabilities = relative / np.sum(relative)
    print(f"Outer source-posterior ESS: {1 / np.sum(probabilities**2):.6g} of {len(relative)}")
    return relative, probabilities


def write_weights(path, log_weights):
    with np.errstate(over="ignore"):
        weights = np.exp(log_weights)
    if not np.all(np.isfinite(weights)) or not np.any(weights > 0):
        raise ValueError("Use the adaptive archive for log weights outside the linear output range")
    with atomic_output(path, "w") as stream:
        np.savetxt(stream, weights)


def write_posterior(path, rows):
    with atomic_output(path, "w") as stream:
        # Whitespace-delimited readers need a token even for missing diagnostics.
        rows.to_csv(stream, sep=" ", index=False, na_rep="nan")
