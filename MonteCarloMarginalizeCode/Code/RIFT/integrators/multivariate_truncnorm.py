"""Draw samples from a multivariate normal restricted to an axis-aligned box."""
import numpy as np
from scipy.stats import truncnorm


def _get_new_bounds(bounds, q):
    """Smallest enclosing box in whitened coordinates for x = q @ z."""
    # Each row of inv(q) is linear in x. Pick the minimizing/maximizing
    # endpoint independently per column instead of enumerating 2**d corners.
    inverse = np.linalg.inv(q)
    a = inverse * bounds[:, 0]
    b = inverse * bounds[:, 1]
    return np.column_stack((np.minimum(a, b).sum(axis=1),
                            np.maximum(a, b).sum(axis=1)))


def sample(mean, cov, bounds, n):
    """Draw n bounded rows or raise if the rejection budget is exhausted."""
    mean = np.asarray(mean, dtype=float).reshape(-1)
    bounds = np.asarray(bounds, dtype=float)
    d = len(mean)
    if bounds.shape != (d, 2) or not np.all(bounds[:, 0] < bounds[:, 1]):
        raise ValueError("Expected one ordered pair of bounds per dimension")
    eigenvalues, vectors = np.linalg.eigh(cov)
    if not np.all(np.isfinite(eigenvalues) & (eigenvalues > 0)):
        raise ValueError("Truncated Gaussian requires a positive definite covariance")
    q = vectors * np.sqrt(eigenvalues)
    lo, hi = _get_new_bounds(bounds - mean[:, None], q).T
    result = np.empty((n, d))
    filled = 0
    # Small components may need many more than n retries. Bound both the
    # total work and the size of a single allocation.
    budget = max(10000, 256 * n)
    batch = n
    while filled < n and budget:
        size = min(batch, budget, 65536)
        z = truncnorm.rvs(lo, hi, size=(size, d))
        x = z @ q.T + mean
        valid = np.all((x > bounds[:, 0]) & (x < bounds[:, 1]), axis=1)
        accepted = x[valid][:n - filled]
        result[filled:filled + len(accepted)] = accepted
        filled += len(accepted)
        budget -= size
        batch = max(n - filled, min(2 * size, 1024))
    if filled != n:
        raise RuntimeError(f"Truncated Gaussian rejection budget exhausted ({filled}/{n} accepted)")
    return result
