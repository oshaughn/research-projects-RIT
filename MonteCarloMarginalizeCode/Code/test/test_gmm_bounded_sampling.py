"""Regression tests for the density actually used by bounded GMM sampling."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import truncnorm

from RIFT.integrators import MonteCarloEnsemble as mc
from RIFT.integrators import gaussian_mixture_model as gm
from RIFT.integrators import multivariate_truncnorm as bounded


@pytest.fixture(autouse=True)
def fixed_rng():
    state = np.random.get_state()
    np.random.seed(123456)
    try:
        yield
    finally:
        np.random.set_state(state)


def mixture(means, sigmas, weights=(.5, .5)):
    model = gm.gmm(len(weights), np.array([[-1., 1.]]))
    model.d = 1
    model.weights = np.array(weights)
    model.means = np.array(means)[:, None]
    model.covariances = np.array(sigmas)[:, None, None] ** 2
    return model


def test_group_labels_are_independent():
    groups = {(i,): mixture([-.5, .5], [.05, .05]) for i in (0, 1)}
    sampler = mc.integrator(2, {k: m.bounds for k, m in groups.items()},
                            groups, 2, n=10000)
    sampler._sample()
    x, y = sampler.sample_array.T
    # Each marginal can be perfect even if two quadrants are completely absent.
    assert np.mean(x * y < 0) == pytest.approx(.5, abs=.03)
    assert abs(np.corrcoef(x, y)[0, 1]) < .05


def test_small_batches_do_not_give_all_residual_rows_to_last_component():
    model = mixture([-.5, .5], [.05, .05], [.25, .75])
    x = np.concatenate([model.sample(2) for _ in range(300)])
    assert np.mean(x < 0) == pytest.approx(.25, abs=.08)


@pytest.mark.parametrize("d", [1, 2])
def test_score_normalizes_each_component_before_mixing(d):
    # Physical coordinates [2, 6] exercise the Jacobian as well as unequal
    # component masses. The second component is very close to the upper edge.
    model = gm.gmm(2, np.tile([2., 6.], (d, 1)))
    model.d = d
    model.weights = np.array([.5, .5])
    model.means = [np.full(d, -.5), np.full(d, .95)]
    model.covariances = [np.eye(d) * s**2 for s in (.1, .2)]
    samples = model.sample(10000)
    assert np.all((samples > 2) & (samples < 6))
    components = []
    for mu, sigma in [(-.5, .1), (.95, .2)]:
        marginal = truncnorm((-1 - mu)/sigma, (1 - mu)/sigma,
                             loc=4 + 2*mu, scale=2*sigma)
        components.append(marginal.pdf(samples).prod(axis=1))
    score = model.score(samples)
    np.testing.assert_allclose(score, np.mean(components, axis=0), rtol=1e-9)
    assert np.mean(components[1] / score) == pytest.approx(1., abs=.01)
    assert model.score(np.full((1, d), 6.1))[0] == 0


def test_rejection_exhaustion_raises(monkeypatch):
    monkeypatch.setattr(bounded.truncnorm, "rvs",
                        lambda lo, hi, size: np.full(size, 2.))
    with pytest.raises(RuntimeError, match="rejection budget"):
        bounded.sample([0.], [[1.]], [[-1., 1.]], 1)


@pytest.mark.parametrize("bad", [False, np.empty((1, 1)), np.full((4, 1), np.nan)])
def test_sampler_rejects_invalid_component_instead_of_broadcasting(monkeypatch, bad):
    model = mixture([0.], [.2], [1.])
    monkeypatch.setattr(bounded, "sample", lambda *args: bad)
    with pytest.raises(ValueError, match="Invalid draw"):
        model.sample(4)


def test_one_row_component_in_a_tight_corner():
    model = gm.gmm(2, np.tile([-1., 1.], (2, 1)))
    model.d = 2
    model.weights = np.array([.0001, .9999])
    model.means = [np.array([.99, .99]), np.array([.95, 0.])]
    model.covariances = [np.array([[.09, -.08999], [-.08999, .09]]), .04*np.eye(2)]
    draws = model.sample(10000)
    assert not np.any(np.all(draws == 0., axis=1))
    assert np.any(np.all(draws > .9, axis=1))


def test_pooled_covariance_includes_between_batch_cross_terms():
    model = gm.gmm(1, np.tile([-1., 1.], (2, 1)))
    model.d, model.N = 2, 30
    model.weights = [1.]
    model.means = [np.array([.3, -.1])]
    model.covariances = [.04 * np.eye(2)]
    batch = SimpleNamespace(weights=[1.], means=[np.array([-.1, .7])],
                            covariances=[.08 * np.eye(2)])
    model._merge(batch, 10)
    np.testing.assert_allclose(model.means[0], [.2, .1])
    np.testing.assert_allclose(model.covariances[0], [[.08, -.06], [-.06, .17]])


def test_refit_corrects_by_proposal_in_log_units():
    recorded = []
    model = SimpleNamespace(update=lambda x, log_sample_weights: recorded.append(log_sample_weights),
                            score=lambda x: np.ones(len(x)))
    sampler = mc.integrator(1, {(0,): np.array([[-1., 1.]])}, {(0,): model},
                            1, n=2, use_lnL=True, tempering_exp=.5)
    sampler.sample_array = np.array([[-.5], [.5]])
    sampler.value_array = np.log([4., 9.])
    sampler.prior_array = np.array([.5, .5])
    sampler.sampling_prior_array = np.array([.25, .75])
    sampler._train()
    np.testing.assert_allclose(recorded[0], np.log([4., 2.]))


def test_degenerate_responsibilities_do_not_destroy_covariance():
    fit = gm.estimator(2)
    fit.d = 2
    fit.means = np.zeros((2, 2))
    fit.adapt = [True, True]
    fit.covariances = [np.eye(2), np.eye(2)]
    # The second component underflows in linear space. Both effectively
    # have a single sample, so neither can estimate its own width.
    fit.p_nk = np.array([[0., -2000.], [-2000., -1000.]])
    with np.errstate(divide="raise", invalid="raise"):
        fit._m_step(2, np.eye(2))
    np.testing.assert_allclose(fit.means, np.eye(2))
    np.testing.assert_allclose(fit.weights, [1., 0.])
    np.testing.assert_allclose(fit.covariances, [np.eye(2), np.eye(2)])
