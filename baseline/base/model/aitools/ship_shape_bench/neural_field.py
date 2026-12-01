"""Differentiable signed-stress models and Bayesian updates in learned features."""

from itertools import chain
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import jacfwd, vmap

from ..iga_hatch_opt.operator import DTYPE, fit


def tensor(values):
    return torch.as_tensor(values, dtype=DTYPE)


def squared_equivalent(combined):
    sx, sy, shear = combined.reshape(*combined.shape[:-1], -1, 3).unbind(dim=-1)
    return (sx - .5 * sy).square() + .75 * sy.square() + 3. * shear.square()


def peak_stress(combined, is_bracket):
    if not is_bracket:
        return combined.abs().amax(dim=(-2, -1))
    return squared_equivalent(combined).clamp_min(1.e-24).amax(dim=(-2, -1)).sqrt()


def upper_toe_peaks(field, loads):
    # The last six probes are the three upper side and three upper platform gauges.
    combined = torch.einsum("tlk,nkp->ntlp", loads, field[..., -18:])
    sites = squared_equivalent(combined).unflatten(-1, (2, 3))
    return sites.clamp_min(1.e-24).amax(dim=(-1, -3)).sqrt()


def peak_adjoint(stress, loads, is_bracket):
    """Derivative of the smoothed envelope with respect to signed probe stresses."""
    temperature = .75
    with torch.enable_grad():
        field = tensor(stress).detach().requires_grad_(True)
        combined = torch.einsum("tlk,nkp->ntlp", loads, field)
        if is_bracket:
            magnitude = squared_equivalent(combined).clamp_min(1.e-24).sqrt()
        else:
            magnitude = combined.abs()
        smooth = temperature * torch.logsumexp(magnitude.flatten(start_dim=2) / temperature, dim=-1)
        gradients = [torch.autograd.grad(smooth[:, col].sum(), field, retain_graph=col + 1 < len(loads))[0].numpy()
                     for col in range(len(loads))]
    return np.stack(gradients, axis=1)


def goal_modes(snapshots, adjoint, scale, rank, reserved=4):
    """Preserve leading envelope sensitivity directions and complete with residual POD."""
    sensitivity = (adjoint * scale).reshape(-1, snapshots.shape[1])
    length = np.linalg.norm(sensitivity, axis=1, keepdims=True)
    standardized = sensitivity / np.maximum(length, 1.e-12)
    _, singular, right = np.linalg.svd(standardized, full_matrices=False)
    leading = right[:min(reserved, rank, int(np.sum(singular > singular[0] * 1.e-10)))]
    remainder = snapshots - (snapshots @ leading.T) @ leading
    _, _, residual_modes = np.linalg.svd(remainder, full_matrices=False)
    basis = np.vstack((leading, residual_modes[:rank - len(leading)]))
    # Residual snapshots are orthogonal to the retained sensitivities up to roundoff.
    if not np.allclose(basis @ basis.T, np.eye(rank), atol=1.e-8, rtol=0.):
        raise ValueError("The residual snapshots do not support the requested orthogonal stress basis.")
    return basis


class DiscrepancyNetwork(nn.Module):
    """Learn a fine-minus-coarse field from a small paired archive."""

    def __init__(self, dimension, coarse_features, mean, spatial_modes):
        super().__init__()
        self.coarse_features = coarse_features
        self.register_buffer("mean", tensor(mean))
        self.register_buffer("modes", tensor(spatial_modes))
        self.hidden = nn.Sequential(nn.Linear(dimension + 8, 32), nn.SiLU(),
                                    nn.Linear(32, 24), nn.SiLU()).to(dtype=DTYPE)
        self.output = nn.Linear(24, len(spatial_modes)).to(dtype=DTYPE)

    def features(self, x):
        return self.hidden(torch.cat((x, self.coarse_features(x)), dim=-1))

    def forward(self, x):
        coeff = self.output(self.features(x))
        return self.mean + (coeff @ self.modes).reshape(*x.shape[:-1], *self.mean.shape)


class LearnedFeatures:
    def __init__(self, model, training_x):
        self.model = model
        with torch.no_grad():
            training = model(tensor(training_x)).numpy()
        self.center = tensor(training.mean(axis=0))
        _, s, right = np.linalg.svd(training - training.mean(axis=0), full_matrices=False)
        widths = np.maximum(s[:8] / np.sqrt(len(training)), .04)
        self.projection = tensor(right[:8].T / widths)

    def __call__(self, x):
        return (self.model(x) - self.center) @ self.projection


class NeuralField:
    """A frozen nonlinear field mean with an online Bayesian linear correction."""

    def __init__(self, model, features, x, observed, scale, modes, transfer=None):
        self.model = model
        self.features = features
        self.transfer = transfer
        self.scale = tensor(scale)
        self.modes = tensor(modes)
        self.shape = observed.shape[1:]
        self.physical_modes = self.modes.reshape(len(modes), *self.shape) * self.scale
        with torch.no_grad():
            phi = self.design(tensor(x)).numpy()
            residual = self.normalize(tensor(observed) - model(tensor(x))).numpy()
            target = self.normalize(tensor(observed)).numpy()
        amplitude = np.std(target @ modes.T, axis=0)
        self.noise = tensor(np.maximum(np.sqrt(np.mean((residual @ modes.T)**2, axis=0)), .12 * amplitude))
        self.precision = 3. * np.eye(phi.shape[1]) + phi.T @ phi / len(phi)

    def normalize(self, field):
        return (field / self.scale).reshape(len(field), -1)

    def design(self, x):
        return torch.cat((torch.ones_like(x[:, :1]), x, self.features(x)), dim=-1)

    def condition(self, x, observed, tangents=None):
        """Update the final linear map with real IGA observations at this fidelity."""
        x = tensor(x)
        with torch.no_grad():
            phi = self.design(x).numpy()
            error = self.normalize(tensor(observed) - self.model(x)).numpy()
            if tangents is not None:
                dphi = vmap(jacfwd(lambda p: self.design(p[None])[0]))(x).numpy()
                dmodel = vmap(jacfwd(lambda p: self.model(p[None])[0]))(x).numpy()
                derivative_residual = (tangents - dmodel) / self.scale.numpy()[..., None]
                weight = np.sqrt(.60 / x.shape[1])
                tangent_rows = np.moveaxis(dphi, -1, 1).reshape(-1, phi.shape[1])
                tangent_errors = np.moveaxis(derivative_residual, -1, 1).reshape(-1, error.shape[1])
                phi = np.vstack((phi, weight * tangent_rows))
                error = np.vstack((error, weight * tangent_errors))
        system = cho_factor(self.precision + phi.T @ phi, lower=True)
        return FieldPosterior(self, tensor(cho_solve(system, phi.T @ error)),
                              tensor(cho_solve(system, np.eye(phi.shape[1]))))


class FieldPosterior:
    def __init__(self, field, correction, covariance):
        self.field, self.correction, self.covariance = field, correction, covariance

    def predict(self, x):
        phi = self.field.design(x)
        updated = (phi @ self.correction).reshape(len(x), *self.field.shape) * self.field.scale
        factor = ((phi @ self.covariance) * phi).sum(dim=1).clamp_min(1.e-12).sqrt()
        return self.field.model(x) + updated, factor[:, None] * self.field.noise

    def mode_covariance(self, left, right):
        covariance = self.field.design(left) @ self.covariance @ self.field.design(right).T
        return self.field.noise.square()[:, None, None] * covariance


def train_fields(benchmark, archive, paired, seed, *, use_rank=True, peak_aware=False, shared_coarse=None,
                 mesh_transfer=False, toe_competition=False):
    t0 = perf_counter()
    if toe_competition and not mesh_transfer:
        raise ValueError("Training the bracket toe contrast requires local mesh transfer.")
    c = slice(0, int(archive["train_size"]))
    f = slice(0, int(paired["train_size"]))
    cx, c_stress = archive["x"][c], archive["stress"][c]
    loads = tensor(sorted({t.loads for t in benchmark.tasks}))
    if shared_coarse is None:
        basis_modes, goal_adjoint = None, None
        if peak_aware:
            coarse_scale = np.maximum(c_stress.std(axis=0).mean(axis=1, keepdims=True), 1.e-8)
            coarse_snapshots = ((c_stress - c_stress.mean(axis=0)) / coarse_scale).reshape(len(cx), -1)
            goal_adjoint = peak_adjoint(c_stress, loads, benchmark.is_bracket)
            basis_modes = goal_modes(coarse_snapshots, goal_adjoint, coarse_scale, 12)
        coarse, fit_record = fit(cx, c_stress, archive["jacobian"][c], rank=12, weight=.60,
                                 goal_weight=.30 if peak_aware else 0., epochs=260, seed=seed,
                                 basis_modes=basis_modes, goal_adjoint=goal_adjoint)
        coarse.requires_grad_(False)
        coarse_features = LearnedFeatures(coarse.network[:-1], cx)
        coarse_field = NeuralField(coarse, coarse_features, cx, c_stress, coarse.scale.numpy(), coarse.modes.numpy())
    else:
        coarse_field = shared_coarse
        coarse_features = coarse_field.features
        fit_record = {"reused_standard_coarse": True}

    x, low, high = paired["x"][f], paired["coarse"][f], paired["fine"][f]
    response = high - low
    mean = response.mean(axis=0)
    scale = np.maximum(response.std(axis=0).mean(axis=1, keepdims=True), 1.e-8)
    normalized = ((response - mean) / scale).reshape(len(x), -1)
    _, s, vectors = np.linalg.svd(normalized, full_matrices=False)
    modes = vectors[:12]
    deviation = np.maximum(s[:12] / np.sqrt(len(x)), .1)
    if peak_aware:
        modes = goal_modes(normalized, peak_adjoint(high, loads, benchmark.is_bracket), scale, 12)
        deviation = np.maximum(np.sqrt(np.mean((normalized @ modes.T)**2, axis=0)), .1)
    spatial_modes = modes * deviation[:, None] * np.broadcast_to(scale, mean.shape).reshape(1, -1)
    torch.manual_seed(seed + 321)
    model = DiscrepancyNetwork(benchmark.dimension, coarse_features, mean, spatial_modes)
    inputs, low_stress, high_stress = tensor(x), tensor(low), tensor(high)
    coefficients = tensor((normalized @ modes.T) / deviation)
    i, j = np.triu_indices(len(x), 1)
    peak = peak_stress(torch.einsum("tlk,nkp->ntlp", loads, high_stress), benchmark.is_bracket)
    gap = peak[i] - peak[j]
    weight = (gap.abs() >= 1.).to(DTYPE) / (1. + gap.abs() / 5.)
    transfer, parameters = None, model.parameters()
    if mesh_transfer:
        if not benchmark.is_bracket:
            raise ValueError("The local stress transfer currently requires the bracket's arranged probe paths.")
        from .bracket_transfer import BracketStressTransfer

        transfer = BracketStressTransfer(int(archive["probe_count"]), float(archive["spacing"]), float(paired["fine_spacing"]))
        transfer_inputs = transfer.inputs(inputs)
        field_scale, field_modes, field_deviation = tensor(scale), tensor(modes), tensor(deviation)
        observed = high_stress - low_stress
        parameters = chain(parameters, transfer.parameters())
    if toe_competition:
        toe_targets = upper_toe_peaks(high_stress, loads)
        gap_targets = toe_targets[..., 0] - toe_targets[..., 1]
    optimizer = torch.optim.AdamW(parameters, lr=.004, weight_decay=.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=180, eta_min=.0004)
    for _ in range(180):
        optimizer.zero_grad(set_to_none=True)
        learned = model.output(model.features(inputs))
        if transfer is None:
            loss = (learned - coefficients).square().mean()
        else:
            local = transfer.correction(transfer_inputs, low_stress)
            field = model.mean + (learned @ model.modes).reshape_as(low_stress) + local
            error = ((field - observed) / field_scale).flatten(start_dim=1)
            modal = (error @ field_modes.T) / field_deviation
            loss = modal.square().mean() + .40 * error.square().mean()
        if use_rank or peak_aware or toe_competition:
            s_f = (low_stress + model.mean + (learned @ model.modes).reshape_as(low_stress)
                   if transfer is None else low_stress + field)
            p_hat = peak_stress(torch.einsum("tlk,nkp->ntlp", loads, s_f), benchmark.is_bracket)
        if use_rank:
            gap_hat = p_hat[i] - p_hat[j]
            rank_loss = (weight * F.softplus(-gap.sign() * gap_hat / 2.)).sum() / weight.sum().clamp_min(1.)
            loss = loss + .35 * rank_loss
        if peak_aware:
            loss = loss + .25 * F.smooth_l1_loss(p_hat / 5., peak / 5.)
        if toe_competition:
            toes = upper_toe_peaks(s_f, loads)
            toe_gap = toes[..., 0] - toes[..., 1]
            loss = (loss + .15 * F.smooth_l1_loss(toes / 5., toe_targets / 5.)
                    + .20 * F.smooth_l1_loss(toe_gap / 5., gap_targets / 5.))
        loss.backward()
        optimizer.step()
        scheduler.step()
    model.eval().requires_grad_(False)
    if transfer is not None:
        transfer.eval().requires_grad_(False)
        with torch.no_grad():
            response = response - transfer.correction(transfer_inputs, low_stress).numpy()
    fine_field = NeuralField(model, LearnedFeatures(model.features, x), x, response, scale, modes, transfer)
    return coarse_field, fine_field, {"train_seconds": perf_counter() - t0, "coarse": fit_record,
                                      "fine_epochs": 180, "fine_rank": len(modes), "rank_weight": .35 if use_rank else 0.,
                                      "peak_aware": peak_aware, "reserved_peak_modes": 4 if peak_aware else 0,
                                      "fine_peak_weight": .25 if peak_aware else 0., "mesh_transfer": mesh_transfer, "toe_competition": toe_competition}
