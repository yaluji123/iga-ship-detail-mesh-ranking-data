"""Differentiable view of the signed-field ordinary Kriging posterior."""

import numpy as np
from scipy.linalg import cho_solve
import torch

from .mf_surrogate import CoarsePosterior
from .neural_field import tensor


def _matern52(x, sites, length):
    distance = torch.linalg.vector_norm(x[:, None, :] - sites[None, :, :], dim=-1)
    z = (5.0**0.5 / length) * distance
    return (1.0 + z + z.square() / 3.0) * torch.exp(-z)


class KernelCoarsePosterior:
    """Reuse the existing offline and online fits while retaining geometry gradients."""

    def __init__(self, model, observed):
        fit = model.kriging
        if model.neural is not None or fit.kernel.global_weight != 1.0:
            raise ValueError("Use one value-only ArchiveModel with an ordinary geometry kernel.")
        posterior = CoarsePosterior([model], list(observed), np.stack(list(observed.values())), 0.0)
        online = posterior.models[0]
        basis = posterior.basis
        self.field = self
        self.modes = tensor(basis.components)
        self._mean = tensor(basis.mean)
        self._scale = tensor(basis.scale)
        self.physical_modes = self.modes.reshape(len(self.modes), *self._mean.shape) * self._scale

        self._offline_sites = tensor(fit.values)
        self._offline_length = fit.kernel.length
        self._offline_inverse = tensor(fit.inverse)
        self._offline_weights = tensor(fit.coefficients)
        self._trend_mean = tensor(fit.centre)
        self._trend_weights = tensor(fit.ones_weights)
        self._trend_precision = fit.trend_precision
        self._global_variance = tensor(fit.variance)

        self._online_sites = tensor(online.x)
        self._online_length = online.length
        self._online_inverse = tensor(cho_solve(online.factor, np.eye(len(online.x))))
        self._online_weights = tensor(online.weights)
        self._online_error_variance = tensor(online.error_scale**2)
        self._remainder_weights = tensor(posterior.remainder_weights)

    def predict(self, x):
        """Return signed stresses and modal standard deviations."""
        offline_cross = _matern52(x, self._offline_sites, self._offline_length)
        online_cross = _matern52(x, self._online_sites, self._online_length)
        latent = self._trend_mean + offline_cross @ self._offline_weights + online_cross @ self._online_weights
        field = latent @ self.modes + online_cross @ self._remainder_weights
        field = self._mean + field.reshape(len(x), *self._mean.shape) * self._scale

        trend_variance = (1.0 - offline_cross @ self._trend_weights).square() / self._trend_precision
        offline_factor = 1.0 - ((offline_cross @ self._offline_inverse) * offline_cross).sum(dim=1) + trend_variance
        online_factor = 1.0 - ((online_cross @ self._online_inverse) * online_cross).sum(dim=1)
        variance = online_factor.clamp_min(0.0)[:, None] * (
            offline_factor.clamp_min(0.0)[:, None] * self._global_variance + self._online_error_variance
        )
        return field, variance.sqrt()
