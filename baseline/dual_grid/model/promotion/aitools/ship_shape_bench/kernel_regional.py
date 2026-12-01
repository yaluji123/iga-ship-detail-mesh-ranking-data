"""Regional Bayesian transfer using a calibrated Matérn feature map."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
import torch

from ..iga_shape_opt.paired import matern
from .neural_field import tensor
from .regional_verification import RegionalRanking


class RegionalMaternMap:
    """Finite-centre prior with full Matérn covariance at the training inputs."""

    def __init__(self, x, coarse, centre, scale, offsets, close):
        self.centre, self.scale = centre, scale
        self.sites = self.inputs(x, coarse)
        distance = cdist(self.sites.numpy(), self.sites.numpy())
        labels = offsets / np.maximum(offsets.std(axis=0), 1.)
        best = (np.inf, None, None)
        for length, nugget in product((.20, .40, .80, 1.60, 3.20), (.0001, .01, .05, .20)):
            gram = matern(distance, length)
            errors = []
            for i, neighbors in enumerate(close):
                keep = ~neighbors
                cov = gram[np.ix_(keep, keep)] + nugget * np.eye(keep.sum())
                design = np.column_stack((np.ones(keep.sum()), labels[keep]))
                inverse = cho_solve(cho_factor(cov, lower=True), design)
                trend = inverse[:, 1:].sum(axis=0) / inverse[:, 0].sum()
                pred = trend + gram[i, keep] @ (inverse[:, 1:] - inverse[:, :1] * trend)
                errors.append(pred - labels[i])
            loss = float(np.mean(np.square(errors)))
            if loss < best[0]:
                best = loss, length, nugget
        loss, self.length, nugget = best
        root = np.linalg.cholesky(matern(distance, self.length) + 1.e-10 * np.eye(len(x)))
        self.whitener = tensor(solve_triangular(root, np.eye(len(x)), lower=True).T * np.sqrt(3. / nugget))
        self.settings = {"kernel": "matern_5_2", "centres": len(x), "length": self.length,
                         "nugget": nugget, "grouped_scaled_cv_loss": loss}

    def inputs(self, x, coarse):
        if coarse.ndim == 3:
            x = x[:, None, :].expand(-1, coarse.shape[1], -1)
        return torch.cat((x, .7 * (coarse - self.centre) / self.scale), dim=-1)

    def __call__(self, x, coarse):
        features = self.inputs(x, coarse)
        radius = (np.sqrt(5.) / self.length) * torch.linalg.vector_norm(
            features[..., None, :] - self.sites, dim=-1)
        kernel = (1. + radius + radius.square() / 3.) * torch.exp(-radius)
        return torch.cat((torch.ones_like(features[..., :1]), kernel @ self.whitener), dim=-1)


class KernelRegionalRanking(RegionalRanking):
    """Use the same regional decision rule with a non-neural transfer model."""

    def __init__(self, benchmark, case, archive, data, *, warm_coarse, coarse_kriging=None):
        self.coarse_kriging = coarse_kriging
        super().__init__(benchmark, case, archive, data, None, warm_coarse=warm_coarse)

    def design_map(self, x, coarse, centre, scale, offsets, close):
        return RegionalMaternMap(x, coarse, centre, scale, offsets, close)

    def coarse_posterior(self, model, observed):
        if self.coarse_kriging is None:
            return super().coarse_posterior(model, observed)
        from .kernel_coarse import KernelCoarsePosterior
        return KernelCoarsePosterior(self.coarse_kriging, {**self.coarse_anchors, **observed})
