"""Matérn field Kriging used by the two ship-detail comparisons."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


LENGTHS = (0.20, 0.40, 0.80, 1.60)


NUGGETS = (1.0e-6, 1.0e-2, 5.0e-2)


GLOBAL_WEIGHTS = (0.0, 0.15, 0.50, 1.0)


def matern(distance, length):
    scaled = np.sqrt(5.0) / length * distance
    return (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)


@dataclass(frozen=True)
class Kernel:
    length: float
    nugget: float
    local_index: int | None = None
    global_weight: float = 1.0

    def evaluate(self, left, right):
        weight = self.global_weight
        covariance = 0.0
        if weight:
            full = cdist(left.reshape(len(left), -1), right.reshape(len(right), -1))
            covariance += weight * matern(full, self.length)
        if weight < 1.0:
            local = cdist(left[:, self.local_index], right[:, self.local_index])
            covariance += (1.0 - weight) * matern(local, self.length)
        return covariance


def trend_system(values, kernel):
    covariance = kernel.evaluate(values, values)
    covariance.flat[::len(values)+1] += kernel.nugget
    inverse = cho_solve(cho_factor(covariance, lower=True), np.eye(len(values)))
    ones_weights = inverse.sum(axis=1)
    total = ones_weights.sum()
    precision = inverse - np.outer(ones_weights, ones_weights) / total
    return inverse, ones_weights, total, precision


class Kriging:
    """Shared geometry covariance with a constant trend for each output."""

    def __init__(self, values, responses, kernel, system=None):
        self.values = values.copy()
        self.kernel = kernel
        self.output_shape = responses.shape[1:]
        target = responses.reshape(len(responses), -1)
        if system is None:
            system = trend_system(values, kernel)
        inverse, ones_weights, total, precision = system
        self.inverse, self.ones_weights, self.trend_precision = inverse, ones_weights, total
        self.centre = ones_weights @ target / total
        self.coefficients = precision @ target
        self.variance = np.maximum(
            0.0, np.sum((target - self.centre) * self.coefficients, axis=0) / (len(values) - 1)
        ).reshape(self.output_shape)
        self.loo_rmse = float(np.sqrt(np.mean(
            (self.coefficients / np.diag(precision)[:, None])**2
        )))

    def predict(self, values):
        cross = self.kernel.evaluate(values, self.values)
        mean = (self.centre + cross @ self.coefficients).reshape((len(values), *self.output_shape))
        trend = (1.0 - cross @ self.ones_weights)**2 / self.trend_precision
        variance_factor = np.maximum(0.0, 1.0 - np.sum((cross @ self.inverse) * cross, axis=1) + trend)
        return mean, variance_factor


def tune_kriging(values, responses, local_index=None):
    if len(values) != len(responses) or len(values) < 3 or not np.isfinite(responses).all():
        raise ValueError("At least three paired finite observations are required.")
    target = np.reshape(responses, (len(values), -1))
    weights = GLOBAL_WEIGHTS if local_index is not None else (1.0,)
    best_score = np.inf
    best_kernel = best_system = None
    for length, nugget, weight in product(LENGTHS, NUGGETS, weights):
        kernel = Kernel(length, nugget, local_index, weight)
        system = trend_system(values, kernel)
        projection = system[-1]
        error = (projection @ target) / np.diag(projection)[:, None]
        score = np.mean(error**2)
        if score < best_score:
            best_score, best_kernel, best_system = score, kernel, system
    return Kriging(values, responses, best_kernel, best_system)
