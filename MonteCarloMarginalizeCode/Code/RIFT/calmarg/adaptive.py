"""Adaptive Gaussian fitting primitives ported from rift_O4d for postprocessing."""

import numpy as np
from scipy.special import logsumexp


def log_prior(nodes, prior_mean, prior_sigma):
    """Independent-Gaussian prior log-pdf for each row of `nodes` (n_real, dim)."""
    z = (nodes - prior_mean) / prior_sigma
    return np.sum(-0.5 * z * z - np.log(prior_sigma * np.sqrt(2 * np.pi)), axis=1)


def _mvn_logpdf(nodes, mean, cov):
    dim = mean.shape[0]
    d = nodes - mean
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, d.T).T          # (n_real, dim)
    quad = np.sum(sol * sol, axis=1)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (quad + logdet + dim * np.log(2 * np.pi))


def fit_proposal(nodes, log_resp, beta, cov_floor=1e-8, cov_inflate=1.0,
                 prior_sigma=None, shrink=None):
    """Tempered weighted-Gaussian fit.  Weights = softmax(beta * log_resp).

    beta in (0,1]: small -> broad (many samples), 1 -> full responsibility weighting.

    prior_sigma : if given (length-dim 1-sigma of the diagonal prior), SHRINK the fitted
        covariance toward diag(prior_sigma**2).  This is essential when the fit is starved
        -- a weighted sample covariance from ~neff effective points cannot constrain the
        dim*(dim+1)/2 entries of a dim-dimensional covariance (cal node space is ~60-D),
        so the UNINFORMED directions otherwise collapse to ~0 variance.  A near-zero
        proposal variance is a near-delta: seeded draws are pinned and the importance
        weights log(prior/proposal) blow up, producing the pathological seeded likelihoods
        we saw.  Shrinking keeps uninformed directions at ~prior width (log_w ~ 0 there).
    shrink : explicit shrinkage weight rho in [0,1] toward the prior; default auto =
        (dim+1)/(dim+1+neff), i.e. ~1 (all prior) when starved, ->0 (all data) when
        neff >> dim.

    Returns (mean, cov)."""
    lw = beta * log_resp
    lw = lw - logsumexp(lw)
    w = np.exp(lw)
    mean = w @ nodes
    d = nodes - mean
    cov = (w[:, None] * d).T @ d
    dim = mean.shape[0]
    if prior_sigma is not None:
        prior_sigma = np.asarray(prior_sigma, dtype=float)
        neff = neff_from_logweights(beta * log_resp)
        rho = shrink if shrink is not None else (dim + 1.0) / (dim + 1.0 + neff)
        rho = float(min(max(rho, 0.0), 1.0))
        cov = (1.0 - rho) * cov_inflate * cov + rho * np.diag(prior_sigma ** 2)
    else:
        cov = cov_inflate * cov
    cov = cov + cov_floor * np.eye(dim)
    return mean, cov


def neff_from_logweights(log_w):
    """Kish effective sample size from log-weights: (sum w)^2 / sum w^2."""
    return float(np.exp(2 * logsumexp(log_w) - logsumexp(2 * log_w)))


def tempering_beta(log_weights, target_fraction):
    """Largest exponent in [0, 1] with the requested Kish ESS fraction."""
    target = max(1.0, target_fraction * len(log_weights))
    if neff_from_logweights(log_weights) >= target:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if neff_from_logweights(mid * log_weights) >= target:
            lo = mid
        else:
            hi = mid
    return lo
