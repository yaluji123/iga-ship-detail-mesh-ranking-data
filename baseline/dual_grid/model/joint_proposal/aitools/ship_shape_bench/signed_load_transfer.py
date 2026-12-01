"""Learn shared signed stress corrections across meshes, before combining loads."""
from dataclasses import dataclass

import numpy as np

from ..iga_shape_opt.paired import tune_kriging
from .neural_field import tensor
from .stress_regions import region_slices

import torch
from torch import nn
from torch.nn import functional as F


FIT_LOADS = ((1., .62), (1., .75), (.85, .95), (1., 1.17))
FIT_SEEDS = (191, 419, 593)


@dataclass
class FieldCoordinates:
    centre: torch.Tensor
    scale: torch.Tensor
    modes: torch.Tensor
    amplitude: torch.Tensor

    @classmethod
    def fit(cls, fields, rank):
        # Stress components are scaled across physical probes, not within each contour.
        centre = fields.mean(axis=0)
        scale = np.maximum(fields.std(axis=(0, -2), keepdims=True)[0], .25)
        standardized = ((fields - centre) / scale).reshape(len(fields), -1)
        _, _, modes = np.linalg.svd(standardized, full_matrices=False)
        modes = modes[:rank]
        amplitude = np.maximum((standardized @ modes.T).std(axis=0), .4)
        return cls(tensor(centre), tensor(scale), tensor(modes), tensor(amplitude))

    def encode(self, fields):
        z = ((fields - self.centre) / self.scale).flatten(1)
        return (z @ self.modes.T) / self.amplitude

    def decode(self, coefficients):
        shape = (*coefficients.shape[:-1], *self.centre.shape)
        return ((coefficients * self.amplitude) @ self.modes).reshape(shape) * self.scale + self.centre


def von_mises_for_loads(fields, loads):
    """Keep signed linear superposition outside the trainable model."""
    sx, sy, shear = torch.einsum("kl,...lsc->...ksc", loads, fields).unbind(dim=-1)
    return (sx.square() - sx * sy + sy.square() + 3. * shear.square()).clamp_min(1.e-24).sqrt()


def regional_peaks(fields, loads, sizes):
    """Recover the maximum on the same physical probes used in training."""
    stress = von_mises_for_loads(fields, loads)
    return torch.stack([stress[..., part].amax(dim=-1) for part in region_slices(sizes)], dim=-1)


def ranking_contrasts(truth):
    left, right = torch.triu_indices(len(truth), len(truth), offset=1)
    differences = truth[left] - truth[right]
    # Prefer engineering-size differences and pairs near the best archived values.
    lowest = truth.amin(dim=0)
    distance = torch.minimum(truth[left], truth[right]) - lowest
    weight = (differences.abs() >= 1.).to(truth.dtype) * (1. + distance / 8.).reciprocal()
    return left, right, differences.sign(), weight


class SignedResidualNetwork(nn.Module):
    """Predict fine and verification stress-mode corrections with a shared trunk."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 48), nn.SiLU(),
                                 nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, outputs))

    def forward(self, z):
        return self.net(z)


class SignedLoadTransfer:
    """Fit common signed stress modes for F, R9 and optionally R8."""

    def __init__(self, x, coarse, fine, verification, *, secondary=None):
        if len(x) < 20 or coarse.shape != fine.shape or coarse.shape != verification.shape:
            raise ValueError("Use paired geometry and signed fields on the same physical probes.")
        if coarse.ndim != 4 or coarse.shape[:2] != (len(x), 2) or coarse.shape[-1] != 3:
            raise ValueError("Expected two signed plane-stress basis fields per geometry.")
        if not all(np.isfinite(v).all() for v in (x, coarse, fine, verification)):
            raise ValueError("The training observations must be finite.")
        if secondary is not None and (secondary.shape != verification.shape or not np.isfinite(secondary).all()):
            raise ValueError("The second verification grid must share the paired signed probe layout.")
        self.coarse_coordinates = FieldCoordinates.fit(coarse, 12)
        offsets = (fine - coarse, verification - coarse)
        if secondary is not None:
            offsets += (secondary - coarse,)
        deltas = np.stack(offsets, axis=1)
        self.transfer_coordinates = FieldCoordinates.fit(deltas, 18)
        self.train_input = self.inputs(tensor(x), tensor(coarse))
        self.train_code = self.transfer_coordinates.encode(tensor(deltas))
        self.true_verification = tensor(verification)
        self.true_secondary = None if secondary is None else tensor(secondary)
        self.train_coarse = tensor(coarse)

    def inputs(self, x, coarse):
        modes = self.coarse_coordinates.encode(coarse)
        return torch.cat((x, .4 * modes), dim=-1)

    def reconstruction(self, coarse, code):
        return coarse.unsqueeze(-4) + self.transfer_coordinates.decode(code)

    def fit_kernel(self):
        return tune_kriging(self.train_input.numpy(), self.train_code.numpy())

    def fit_networks(self, *, ranking, epochs=180, seeds=FIT_SEEDS):
        loads = tensor(FIT_LOADS)
        truth = von_mises_for_loads(self.true_verification, loads).amax(dim=-1)
        if self.true_secondary is not None:
            secondary_truth = von_mises_for_loads(self.true_secondary, loads).amax(dim=-1)
            truth = torch.stack((truth, secondary_truth), dim=1)
        left, right, sign, weight = ranking_contrasts(truth)
        networks, training_losses = [], []
        for seed in seeds:
            torch.manual_seed(seed)
            net = SignedResidualNetwork(self.train_input.shape[-1], self.train_code.shape[-1]).double()
            optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.004)
            for _ in range(epochs):
                coefficients = net(self.train_input)
                loss = F.smooth_l1_loss(coefficients, self.train_code)
                if ranking:
                    fields = self.reconstruction(self.train_coarse, coefficients)
                    target = fields[:, 1] if self.true_secondary is None else fields[:, 1:]
                    peak = von_mises_for_loads(target, loads).amax(dim=-1)
                    signed_difference = sign * (peak[left] - peak[right])
                    rank_loss = (weight * F.softplus(-signed_difference / 2.)).sum() / weight.sum().clamp_min(1.)
                    loss = loss + .18 * rank_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            networks.append(net.requires_grad_(False).eval())
            training_losses.append(float(loss.detach()))
        return tuple(networks), training_losses

    def predict_networks(self, x, coarse, networks):
        features = self.inputs(x, coarse)
        return torch.stack([self.reconstruction(coarse, m(features)) for m in networks])

    def predict_kernel(self, x, coarse, kernel):
        mean, _ = kernel.predict(self.inputs(x, coarse).detach().numpy())
        return self.reconstruction(coarse, tensor(mean))[None]
