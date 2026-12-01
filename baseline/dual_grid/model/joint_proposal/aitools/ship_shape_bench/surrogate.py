"""Value-only Kriging and a sensitivity-trained neural prior with Bayesian correction."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from ..iga_shape_opt.paired import matern, tune_kriging


@dataclass(frozen=True)
class StressBasis:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray

    def encode(self, stress):
        x = ((stress - self.mean) / self.scale).reshape(*stress.shape[:-2], self.mean.size)
        return x @ self.components.T

    def decoder(self, loads):
        load_matrix = np.asarray(loads, dtype=float)
        raw = self.components.reshape(len(self.components), *self.mean.shape) * self.scale
        modes = np.einsum("ab,kbc->kac", load_matrix, raw)
        return load_matrix @ self.mean, modes


class ArchiveModel:
    def __init__(self, name, x, stress, basis, neural=None):
        self.name = name
        self.basis = basis
        self.neural = neural
        self.prior_seconds = 0.
        started = perf_counter()
        residual = basis.encode(stress) - self.prior(x)
        self.kriging = tune_kriging(x, residual)
        self.fit_seconds = perf_counter() - started
        latent_rms = np.sqrt(np.mean(basis.encode(stress)**2, axis=0))
        self.floor = np.maximum(0.035 * latent_rms, 1.0e-4)

    def prior(self, x):
        if self.neural is None:
            return np.zeros((len(x), len(self.basis.components)))
        import torch

        with torch.no_grad():
            return self.neural.network(torch.as_tensor(x, dtype=torch.float64)).numpy()

    def predict(self, x):
        value, variance_factor = self.kriging.predict(x)
        sigma2 = variance_factor[:, None] * self.kriging.variance[None, :]
        return self.prior(x) + value, sigma2


class OnlineModel:
    def __init__(self, offline, x, stress):
        self.offline = offline
        self.x = np.asarray(x)
        self.length = 0.50
        prediction, _ = offline.predict(self.x)
        errors = offline.basis.encode(stress) - prediction
        covariance = self.kernel(self.x)
        covariance.flat[::len(x) + 1] += 1.0e-6
        self.factor = cho_factor(covariance, lower=True)
        self.weights = cho_solve(self.factor, errors)
        self.error_scale = np.maximum(np.sqrt(np.mean(errors**2, axis=0)), offline.floor)

    def kernel(self, x):
        return matern(cdist(x, self.x), self.length)

    def predict(self, x):
        mu, sig2 = self.offline.predict(x)
        cov = self.kernel(x)
        precision = cho_solve(self.factor, cov.T).T
        variance_factor = np.maximum(0., 1. - np.sum(cov * precision, axis=1))
        variance = variance_factor[:, None] * (sig2 + self.error_scale**2)
        return mu + cov @ self.weights, np.sqrt(np.maximum(variance, 0.))


def build_models(x, stress, derivative, seed, epochs, rank, include_ablation):
    from ..iga_hatch_opt.operator import fit

    trained, trained_info = fit(x, stress, derivative, rank=rank, weight=0.60,
                                goal_weight=0., epochs=epochs, seed=seed)
    basis = StressBasis(trained.mean.numpy(), trained.scale.numpy(), trained.modes.numpy())
    kriging = ArchiveModel("kriging", x, stress, basis)
    neural = ArchiveModel("neural_residual", x, stress, basis, trained)
    neural.prior_seconds = trained_info["fit_seconds"]
    models = [kriging, neural]
    if include_ablation:
        value, value_info = fit(x, stress, derivative, rank=rank, weight=0., goal_weight=0., epochs=epochs, seed=seed)
        model = ArchiveModel("neural_value_residual", x, stress, basis, value)
        model.prior_seconds = value_info["fit_seconds"]
        models.append(model)
    return models
