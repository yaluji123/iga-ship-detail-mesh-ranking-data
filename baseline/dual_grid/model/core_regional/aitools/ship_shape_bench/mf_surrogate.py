"""Full-field coarse-to-fine discrepancy and a calibrated neural coarse prior."""

from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from ..iga_shape_opt.paired import matern, tune_kriging
from .surrogate import OnlineModel


def decode(basis, coefficients):
    values = (coefficients @ basis.components).reshape(len(coefficients), *basis.mean.shape)
    return basis.mean + basis.scale * values


class FineDiscrepancy:
    """Fit signed fine-minus-coarse stresses without dropping local probe information."""

    def __init__(self, basis, x, coarse, fine):
        t0 = perf_counter()
        self.basis = basis
        target = ((fine - coarse) / basis.scale).reshape(len(x), -1)
        self.kriging = tune_kriging(x, target)
        u = basis.components.T
        centered = (target - self.kriging.centre) @ u
        weights = self.kriging.coefficients @ u
        self.projected_variance = np.maximum(0., np.sum(centered * weights, axis=0) / (len(x) - 1))
        self.floor = np.maximum(0.025 * np.sqrt(np.mean((target @ u)**2, axis=0)), 1.e-4)
        self.seconds = perf_counter() - t0

    def predict(self, x):
        mean, factor = self.kriging.predict(x)
        return mean, factor[:, None] * self.projected_variance


class FinePosterior:
    def __init__(self, archive, x, paired_delta):
        self.archive = archive
        self.x = np.asarray(x)
        if not len(self.x):
            return
        target = (paired_delta / archive.basis.scale).reshape(len(x), -1)
        initial, _ = archive.predict(self.x)
        error = target - initial
        covariance = self.kernel(self.x)
        covariance.flat[::len(x) + 1] += 1.e-6
        self.factor = cho_factor(covariance, lower=True)
        self.coefficients = cho_solve(self.factor, error)
        self.radius = np.maximum(np.sqrt(np.mean((error @ archive.basis.components.T)**2, axis=0)), archive.floor)

    def kernel(self, x):
        return matern(cdist(x, self.x), 0.50)

    def predict(self, x):
        mean, variance = self.archive.predict(x)
        if len(self.x):
            covariance = self.kernel(x)
            variance_factor = np.maximum(0., 1. - np.sum(covariance * cho_solve(self.factor, covariance.T).T, axis=1))
            mean += covariance @ self.coefficients
            variance = variance_factor[:, None] * (variance + self.radius**2)
        basis = self.archive.basis
        return basis.scale * mean.reshape(len(x), *basis.mean.shape), variance

    def mode_covariance(self, left, right):
        """Use the separable covariance with the marginal variances of predict."""
        global_fit = self.archive.kriging
        a = global_fit.kernel.evaluate(left, global_fit.values)
        b = global_fit.kernel.evaluate(right, global_fit.values)
        global_covariance = (global_fit.kernel.evaluate(left, right) - a @ global_fit.inverse @ b.T
                             + np.outer(1. - a @ global_fit.ones_weights, 1. - b @ global_fit.ones_weights)
                             / global_fit.trend_precision)
        modes = self.archive.projected_variance[:, None, None] * global_covariance
        if not len(self.x):
            return modes
        local_covariance = matern(cdist(left, right), .50) - self.kernel(left) @ cho_solve(self.factor, self.kernel(right).T)
        return local_covariance * (modes + self.radius[:, None, None]**2)


class CoarsePosterior:
    def __init__(self, models, shapes, stress, neural_weight):
        self.models = [OnlineModel(model, shapes, stress) for model in models]
        self.basis = models[0].basis
        self.neural_weight = neural_weight
        # Add the part of measured coarse stresses outside the common POD subspace.
        remaining = ((stress - decode(self.basis, self.basis.encode(stress))) / self.basis.scale).reshape(len(shapes), -1)
        self.remainder_weights = cho_solve(self.models[0].factor, remaining)

    def components(self, x):
        remaining = self.models[0].kernel(x) @ self.remainder_weights
        remaining = self.basis.scale * remaining.reshape(len(x), *self.basis.mean.shape)
        return [(decode(self.basis, z) + remaining, sd**2, z) for z, sd in (model.predict(x) for model in self.models)]

    def forecast_errors(self, x, actual):
        return [float(np.mean(((pred[0] - actual) / self.basis.scale)**2)) for pred, _, _ in self.components(x)]

    def predict(self, x):
        estimates = self.components(x)
        mean, var, latent = estimates[0]
        if len(estimates) == 2:
            neural, neural_var, neural_latent = estimates[1]
            w = self.neural_weight
            var = (1. - w) * var + w * neural_var + w * (1. - w) * (latent - neural_latent)**2
            mean = (1. - w) * mean + w * neural
        return mean, var
