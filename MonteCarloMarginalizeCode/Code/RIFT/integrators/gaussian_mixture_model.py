# -*- coding: utf-8 -*-
'''
Gaussian Mixture Model
----------------------
Fit a Gaussian Mixture Model (GMM) to data and draw samples from it. Uses the
Expectation-Maximization algorithm.

Weighted data GMM formulae: different from framework in eg. https://arxiv.org/pdf/1509.01509.pdf
'''


from six.moves import range

import numpy as np
from scipy.stats import multivariate_normal,norm
try:
    from scipy.stats._mvn import mvnun # integrates multivariate normal distributions in rectangular domains - used for normalization
except:
    from scipy.stats.mvn import mvnun # integrates multivariate normal distributions in rectangular domains - used for normalization
    #   warning: previously scipy.stats.mvn.
#from scipy.misc import logsumexp
from scipy.special import logsumexp
from . import multivariate_truncnorm as truncnorm
import itertools


# Equation references are from Numerical Recipes for general GMM and
# https://www.cs.nmsu.edu/~joemsong/publications/Song-SPIE2005-updated.pdf for
# online updating features


class estimator:
    '''
    Base estimator class for GMM

    Parameters
    ----------
    k : int
        Number of Gaussian components
    max_iters : int
        Maximum number of Expectation-Maximization iterations
    '''

    def __init__(self, k, max_iters=100, tempering_coeff=1e-8,adapt=None):
        self.k = k # number of gaussian components
        self.max_iters = max_iters # maximum number of iterations to convergence
        self.means = [None] * k
        self.covariances =[None] * k
        self.weights = [None] * k
        self.adapt = [None] * k
        if adapt:
            self.adapt = adapt
        self.d = None
        self.p_nk = None
        self.log_prob = None
        self.cov_avg_ratio = 0.05
        self.epsilon = 1e-4
        self.tempering_coeff = tempering_coeff

    def _initialize(self, n, sample_array, log_sample_weights=None):
        p_weights = np.exp(log_sample_weights - np.max(log_sample_weights)).flatten()
        p_weights[np.isnan(p_weights)] = 0 # zero out the nan weights
        p_weights /= np.sum(p_weights)
        self.means = sample_array[np.random.choice(n, self.k, p=p_weights.astype(sample_array.dtype)), :]
        self.covariances = [np.identity(self.d)] * self.k
        self.weights = np.ones(self.k) / self.k
        self.adapt = [True] * self.k

    def _e_step(self, n, sample_array, log_sample_weights=None):
        '''
        Expectation step
        '''
        if log_sample_weights is None:
            log_sample_weights = np.zeros(n)
        p_nk = np.empty((n, self.k))
        for index in range(self.k):
            mean = self.means[index]
            cov = self.covariances[index]
            log_p = np.log(self.weights[index]) if self.weights[index] > 0 else -np.inf
            log_pdf = multivariate_normal.logpdf(x=sample_array, mean=mean, cov=cov, allow_singular=True) # (16.1.4)
            # note that allow_singular=True in the above line is probably really dumb and
            # terrible, but it seems to occasionally keep the whole thing from blowing up
            # so it stays for now
            p_nk[:,index] = log_pdf + log_p # (16.1.5)
        p_xn = logsumexp(p_nk, axis=1)#, keepdims=True) # (16.1.3)
        self.p_nk = p_nk - p_xn[:,np.newaxis] # (16.1.5)
        # normalize log sample weights as well, before modifying things with them
        self.p_nk += log_sample_weights[:,np.newaxis]  -         logsumexp(log_sample_weights) 
        self.log_prob = np.sum(p_xn + log_sample_weights) # (16.1.2)

    def _m_step(self, n, sample_array):
        '''
        Maximization step
        '''
        # Normalize responsibilities per component *before* exponentiation.
        # A small component can otherwise have zero total linear weight.
        log_mass = logsumexp(self.p_nk, axis=0)
        if not np.isfinite(logsumexp(log_mass)):
            raise ValueError("No finite GMM responsibility mass")
        for index in range(self.k):
            if not self.adapt[index] or not np.isfinite(log_mass[index]):
                continue
            weights = np.exp(self.p_nk[:, index] - log_mass[index])
            mean = weights @ sample_array
            self.means[index] = mean
            # A component concentrated on a single point cannot estimate a
            # full covariance. Keep its previous width until it has support.
            if 1. / np.sum(weights**2) < self.d + 1:
                continue
            diff = sample_array - mean
            cov = (weights[:, None] * diff).T @ diff
            if np.all(np.diag(cov) > 0):
                self.covariances[index] = self._near_psd(cov)
        self.weights = np.exp(log_mass - logsumexp(log_mass))

    def _tol(self, n):
        '''
        Scale tolerance with number of dimensions, number of components, and
        number of samples
        '''
        return (self.d * self.k * n) * 10e-4

    def _near_psd(self, x):
        '''
        Calculates the nearest postive semi-definite matrix for a correlation/covariance matrix
        
        Code from here:
        https://stackoverflow.com/questions/10939213/how-can-i-calculate-the-nearest-positive-semi-definite-matrix
        '''
        n = x.shape[0]
        var_list = np.array([np.sqrt(x[i,i]) for i in range(n)])
        y = np.array([[x[i, j]/(var_list[i]*var_list[j]) for i in range(n)] for j in range(n)])
        while True:
            epsilon = self.epsilon
            if min(np.linalg.eigvals(y)) > epsilon:
                return x

            # Removing scaling factor of covariance matrix
            var_list = np.array([np.sqrt(x[i,i]) for i in range(n)])
            y = np.array([[x[i, j]/(var_list[i]*var_list[j]) for i in range(n)] for j in range(n)])

            # getting the nearest correlation matrix
            eigval, eigvec = np.linalg.eig(y)
            val = np.matrix(np.maximum(eigval, epsilon))
            vec = np.matrix(eigvec)
            T = 1/(np.multiply(vec, vec) * val.T)
            T = np.matrix(np.sqrt(np.diag(np.array(T).reshape((n)) )))
            B = T * vec * np.diag(np.array(np.sqrt(val)).reshape((n)))
            near_corr = B*B.T    

            # returning the scaling factors
            near_cov = np.array([[near_corr[i, j]*(var_list[i]*var_list[j]) for i in range(n)] for j in range(n)])
            if np.isreal(near_cov).all():
                break
            else:
                x = near_cov.real
        return near_cov
    
    def fit(self, sample_array, log_sample_weights):
        '''
        Fit the model to data

        Parameters
        ----------
        sample_array : np.ndarray
            Array of samples to fit
        log_sample_weights : np.ndarray
            Weights for samples
        '''
        n, self.d = sample_array.shape
        self._initialize(n, sample_array, log_sample_weights)
        prev_log_prob = 0
        self.log_prob = float('inf')
        count = 0
        while abs(self.log_prob - prev_log_prob) > self._tol(n) and count < self.max_iters:
            prev_log_prob = self.log_prob
            self._e_step(n, sample_array, log_sample_weights)
            self._m_step(n, sample_array)
            count += 1
        for index in range(self.k):
            cov = self.covariances[index]
            # temper
            #   - note this introduces a PREFERRED LENGTH SCALE into the problem, which is dangerous
            cov = (cov + self.tempering_coeff * np.eye(self.d)) / (1 + self.tempering_coeff)
            self.covariances[index] = cov

    def print_params(self):
        '''
        Prints the model's parameters in an easily-readable format
        '''
        if self.d ==1:
            print("GMM:   component wt mean std ")
        for i in range(self.k):
            mean = self.means[i]
            cov = self.covariances[i]
            weight = self.weights[i]
            if self.d >1:
                print('________________________________________\n')
                print('Component', i)
                print('Mean')
                print(mean)
                print('Covaraince')
                print(cov)
                print('Weight')
                print(weight, '\n')
            else:
                print(i, weight, mean[0], np.sqrt(cov[0,0]))


class gmm:
    '''
    More sophisticated implementation built on top of estimator class

    Includes functionality to update with new data rather than re-fit, as well
    as sampling and scoring of samples.

    Parameters
    ----------
    k : int
        Number of Gaussian components
    max_iters : int
        Maximum number of Expectation-Maximization iterations
    '''

    def __init__(self, k, bounds, max_iters=1000,epsilon=None,tempering_coeff=1e-8):
        self.k = k
        self.bounds = bounds
        #self.tol = tol
        self.max_iters = max_iters
        self.means = [None] * k
        self.covariances =[None] * k
        self.weights = [None] * k
        self.adapt = [True] * k
        self.d = None
        self.p_nk = None
        self.log_prob = None
        self.N = 0
        self.epsilon =epsilon
        if self.epsilon is None:
            self.epsilon = 1e-6  # allow very strong correlations
        else:
            self.epsilon=epsilon
        self.tempering_coeff = tempering_coeff

    def _normalize(self, samples):
        n, d = samples.shape
        out = np.empty((n, d))
        for i in range(d):
            [llim, rlim] = self.bounds[i]
            out[:,i] = (2.0 * samples[:,i] - (rlim + llim)) / (rlim - llim)
        return out

    def _unnormalize(self, samples):
        n, d = samples.shape
        out = np.empty((n, d))
        for i in range(d):
            [llim, rlim] = self.bounds[i]
            out[:,i] = 0.5 * ((rlim - llim) * samples[:,i] + (llim + rlim))
        return out

    def fit(self, sample_array, log_sample_weights=None):
        '''
        Fit the model to data

        Parameters
        ----------
        sample_array : np.ndarray
            Array of samples to fit
        sample_weights : np.ndarray
            Weights for samples
        '''
        self.N, self.d = sample_array.shape
        if log_sample_weights is None:
            log_sample_weights = np.zeros(self.N)
        # just use base estimator
        model = estimator(self.k, tempering_coeff=self.tempering_coeff,adapt=self.adapt)
        model.fit(self._normalize(sample_array), log_sample_weights)
        self.means = model.means
        self.covariances = model.covariances
        self.weights = model.weights
        self.p_nk = model.p_nk
        self.log_prob = model.log_prob

    def _match_components(self, new_model):
        '''
        Match components in new model to those in current model by minimizing the
        net Mahalanobis between all pairs of components
        '''
        orders = list(itertools.permutations(list(range(self.k)), self.k))
        distances = np.empty(len(orders))
        index = 0
        for order in orders:
            dist = 0
            i = 0
            for j in order:
                # get Mahalanobis distance between current pair of components
                diff = new_model.means[j] - self.means[i]
                cov_inv = np.linalg.inv(self.covariances[i])
                temp_cov_inv = np.linalg.inv(new_model.covariances[j])
                dist += np.sqrt(np.dot(np.dot(diff, cov_inv), diff))
                dist += np.sqrt(np.dot(np.dot(diff, temp_cov_inv), diff))
                i += 1
            distances[index] = dist
            index += 1
        return orders[np.argmin(distances)] # returns order which gives minimum net Mahalanobis distance

    def _merge(self, new_model, M):
        '''
        Merge corresponding components of new model and old model

        Refer to paper linked at the top of this file

        M is the number of samples that the new model was fit using
        '''
        order = self._match_components(new_model)
        for i in range(self.k):
            j = order[i] # get corresponding component
            old_mean = self.means[i]
            temp_mean = new_model.means[j]
            old_cov = self.covariances[i]
            temp_cov = new_model.covariances[j]
            old_weight = self.weights[i]
            temp_weight = new_model.weights[j]
            denominator = (self.N * old_weight) + (M * temp_weight) # this shows up a lot so just compute it once
            if denominator == 0:
                continue  # zero weight in both batches
            # The between-batch term is a full outer product. Elementwise
            # products of 1-D means broadcast a vector across every row and
            # can make a valid covariance asymmetric.
            fraction = M * temp_weight / denominator
            delta = temp_mean - old_mean
            mean = old_mean + fraction * delta
            cov = ((1 - fraction) * old_cov + fraction * temp_cov
                   + fraction * (1 - fraction) * np.outer(delta, delta))
            # check for positive-semidefinite
            cov = self._near_psd(cov)
            # start equation (8)
            weight = denominator / (self.N + M)
            # update everything
            self.means[i] = mean
            self.covariances[i] = cov
            self.weights[i] = weight

    def _near_psd(self, x):
        '''
	Calculates the nearest postive semi-definite matrix for a correlation/covariance matrix

        Code from here:
        https://stackoverflow.com/questions/10939213/how-can-i-calculate-the-nearest-positive-semi-definite-matrix
        '''
        n = x.shape[0]
        var_list = np.array([np.sqrt(x[i,i]) for i in range(n)])
        y = np.array([[x[i, j]/(var_list[i]*var_list[j]) for i in range(n)] for j in range(n)])
        while True:
            epsilon = self.epsilon
            if min(np.linalg.eigvals(y)) > epsilon:
                return x

            # Removing scaling factor of covariance matrix
            var_list = np.array([np.sqrt(x[i,i]) for i in range(n)])
            y = np.array([[x[i, j]/(var_list[i]*var_list[j]) for i in range(n)] for j in range(n)])

            # getting the nearest correlation matrix
            eigval, eigvec = np.linalg.eig(y)
            val = np.matrix(np.maximum(eigval, epsilon))
            vec = np.matrix(eigvec)
            T = 1/(np.multiply(vec, vec) * val.T)
            T = np.matrix(np.sqrt(np.diag(np.array(T).reshape((n)) )))
            B = T * vec * np.diag(np.array(np.sqrt(val)).reshape((n)))
            near_corr = B*B.T    

            # returning the scaling factors
            near_cov = np.array([[near_corr[i, j]*(var_list[i]*var_list[j]) for i in range(n)] for j in range(n)])
            if np.isreal(near_cov).all():
                break
            else:
                x = near_cov.real
        return near_cov

    def update(self, sample_array, log_sample_weights=None):
        '''
        Updates the model with new data without doing a full retraining.

        Parameters
        ----------
        sample_array : np.ndarray
            Array of samples to fit
        sample_weights : np.ndarray
            Weights for samples
        '''
        self.tempering_coeff = max(self.tempering_coeff / 2, 1e-12)
        new_model = estimator(self.k, self.max_iters, self.tempering_coeff)
        # Strip non-finite training data
        indx_ok = np.isfinite(log_sample_weights)  
        new_model.fit(self._normalize(sample_array[indx_ok]), log_sample_weights[indx_ok])
        M, _ = sample_array.shape
        self._merge(new_model, M)
        self.N += M

    def _mixture_weights(self):
        weights = np.asarray(self.weights, dtype=float).reshape(-1)
        total = weights.sum()
        if (weights.size != self.k or not np.isfinite(total)
                or total <= 0 or np.any(weights < 0)):
            raise ValueError("Invalid GMM component weights")
        return weights / total

    def score(self, sample_array, assume_normalized=True):
        """Density of the component-wise truncated mixture in physical units."""
        x = self._normalize(sample_array)
        n, d = x.shape
        scores = np.zeros(n)
        lo, hi = -np.ones(d), np.ones(d)
        for i, weight in enumerate(self._mixture_weights()):
            if weight == 0:
                continue
            mean = np.asarray(self.means[i]).reshape(d)
            cov = self.covariances[i]
            if d == 1:
                sigma = np.sqrt(cov[0, 0])
                pdf = norm.pdf(x[:, 0], loc=mean[0], scale=sigma)
                # Reflect an upper-tail interval to avoid subtracting two
                # CDFs rounded to one.
                mu = abs(mean[0])
                mass = norm.cdf((1 - mu) / sigma) - norm.cdf((-1 - mu) / sigma)
            else:
                pdf = multivariate_normal.pdf(x, mean=mean, cov=cov)
                mass = mvnun(lo, hi, mean, cov)[0]
            if not np.isfinite(mass) or mass <= 0:
                raise ValueError(f"GMM component {i} has no numerical mass inside the bounds")
            # sample() selects a component first, then truncates that
            # component. A single mixture-wide normalizer changes the weights.
            scores += weight * (pdf / mass)

        volume = np.prod(self.bounds[:, 1] - self.bounds[:, 0])
        scores *= 2.0**d / volume
        scores[np.any((x < -1) | (x > 1), axis=1)] = 0.
        return scores

    def sample(self, n, use_bounds=True):
        """Draw n rows, independently ordering the components for each group."""
        # Residual allocation preserves E[count_i] = n * weight_i, including
        # components smaller than one row. Never give all leftovers to the last.
        expected = n * self._mixture_weights()
        counts = np.floor(expected).astype(int)
        remaining = n - counts.sum()
        if remaining:
            residual = expected - counts
            counts += np.random.multinomial(remaining, residual / residual.sum())

        samples = np.empty((n, self.d))
        bounds = np.tile([-1., 1.], (self.d, 1))
        start = 0
        for i, count in enumerate(counts):
            if count == 0:
                continue
            mean, cov = self.means[i], self.covariances[i]
            if use_bounds:
                draws = truncnorm.sample(mean, cov, bounds, count)
            else:
                draws = np.random.multivariate_normal(mean, cov, count)
            # In particular, a scalar False would broadcast to a whole
            # component at the physical midpoint.
            if (np.shape(draws) != (count, self.d) or not np.isrealobj(draws)
                    or not np.all(np.isfinite(draws))):
                raise ValueError(f"Invalid draw from GMM component {i}")
            samples[start:start + count] = draws
            start += count

        # _sample joins different groups by row and multiplies their PDFs.
        # Component-ordered rows would couple the groups even with independent RNGs.
        if self.k > 1:
            np.random.shuffle(samples)
        return self._unnormalize(samples)

    def print_params(self):
        '''
        Prints the model's parameters in an easily-readable format
        '''
        if self.d ==1:
            print("GMM:   component wt mean_correct mean_normed std_normed ")
        for i in range(self.k):
            mean = self.means[i]
            cov = self.covariances[i]
            weight = self.weights[i]
            if self.d >1:
                print('________________________________________\n')
                print('Component', i)
                print('Mean (scaled and unscaled)')
                print(mean, self._unnormalize(np.array([mean])))
                print('Covariance')
                print(cov)
                print('Weight')
                print(weight, '\n')
            else:
                print(i, weight, self._unnormalize(np.array([mean]))[0,0], mean[0], np.sqrt(cov[0,0]))
