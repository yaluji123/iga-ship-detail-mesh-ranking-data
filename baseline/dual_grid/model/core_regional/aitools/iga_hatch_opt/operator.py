"""A reduced stress-profile model with optional shape-gradient supervision."""

from time import perf_counter

import numpy as np
from scipy.special import softmax
import torch
from torch import nn
from torch.func import jacfwd, vmap


DTYPE = torch.float64
TRAIN_LOAD_RATIOS = (0., 0.31, 0.69, 1.45)
TEST_LOAD_RATIOS = (0.50, 1.00, 1.30)


def envelope_weights(stress, ratios, temperature=0.75):
    loads = np.column_stack((np.ones(len(ratios)), ratios))
    combined = np.einsum("lm,nmp->nlp", loads, stress)
    magnitudes = np.concatenate((combined, -combined), axis=-1)
    weights = softmax(magnitudes / temperature, axis=-1)
    signs = weights[..., :stress.shape[-1]] - weights[..., stress.shape[-1]:]
    return np.einsum("lm,nlp->nlmp", loads, signs)


class StressOperator(nn.Module):
    def __init__(self, mean, scale, modes, features=3):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=DTYPE))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=DTYPE))
        self.register_buffer("modes", torch.as_tensor(modes, dtype=DTYPE))
        self.network = nn.Sequential(nn.Linear(features, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                     nn.Linear(64, len(modes))).to(dtype=DTYPE)

    def forward(self, x):
        field = (self.network(x) @ self.modes).reshape(*x.shape[:-1], *self.mean.shape)
        return self.mean + self.scale * field

    def prediction(self, x):
        with torch.no_grad():
            return self(torch.as_tensor(x, dtype=DTYPE)).numpy()

    def prediction_jacobian(self, x):
        x = torch.as_tensor(x, dtype=DTYPE)
        with torch.no_grad():
            return self(x).numpy(), jacfwd(self)(x).numpy()

    @classmethod
    def restore(cls, checkpoint):
        state = checkpoint["state_dict"]
        model = cls(state["mean"], state["scale"], state["modes"], state["network.0.weight"].shape[1])
        model.load_state_dict(state)
        return model.eval()


def fit(x, stress, jacobian, *, rank, weight, goal_weight, epochs, seed, basis_modes=None, goal_adjoint=None):
    started = perf_counter()
    torch.manual_seed(seed)
    mean = stress.mean(axis=0)
    scale = np.maximum(stress.std(axis=0).mean(axis=1, keepdims=True), 1.0e-8)
    scaled = ((stress - mean) / scale).reshape(len(x), -1)
    _, singular, vectors = np.linalg.svd(scaled, full_matrices=False)
    modes = vectors[:rank].copy() if basis_modes is None else np.asarray(basis_modes)
    if basis_modes is not None and modes.shape != (rank, scaled.shape[1]):
        raise ValueError("The stress basis does not match the requested rank and observation layout.")
    features = x.shape[1]
    model = StressOperator(mean, scale, modes, features)

    points = torch.as_tensor(x, dtype=DTYPE)
    values = torch.as_tensor(scaled @ modes.T, dtype=DTYPE)
    tangents = ((jacobian / scale[..., None]).reshape(len(points), -1, features) if weight else None)
    targets = torch.as_tensor(np.einsum("v d,n d k->n v k", modes, tangents), dtype=DTYPE) if weight else None
    if goal_weight:
        weighted = envelope_weights(stress, TRAIN_LOAD_RATIOS) if goal_adjoint is None else goal_adjoint
        goal = np.einsum("nlmp,nmpd->nld", weighted, jacobian)
        stress_modes = modes.reshape(len(modes), *mean.shape) * scale
        projection = np.einsum("nlmp,rmp->nlr", weighted, stress_modes)
        rms = np.maximum(np.sqrt(np.mean(goal**2, axis=(0, 2))[None, :, None]), 1.0e-8)
        goal = torch.as_tensor(goal / rms, dtype=DTYPE)
        projection = torch.as_tensor(projection / rms, dtype=DTYPE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.007, weight_decay=1.0e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0004)
    tangent_network = vmap(jacfwd(model.network)) if weight or goal_weight else None
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = (model.network(points) - values).square().mean()
        if tangent_network is not None:
            slopes = tangent_network(points)
        if weight:
            loss = loss + weight * (slopes - targets).square().mean()
        if goal_weight:
            loss = loss + goal_weight * (projection @ slopes - goal).square().mean()
        loss.backward()
        optimizer.step()
        schedule.step()

    variation = np.sum(singular[:rank]**2) if basis_modes is None else np.sum((scaled @ modes.T)**2)
    return model.eval(), {"epochs": epochs, "rank": len(modes), "derivative_weight": weight, "goal_weight": goal_weight,
                          "seed": seed, "fit_seconds": perf_counter() - started,
                          "retained_training_variation": float(variation / np.sum(singular**2))}


def score(model, x, exact, exact_jacobian):
    variables = torch.as_tensor(x, dtype=DTYPE)
    with torch.no_grad():
        stress = model(variables).numpy()
        derivative = vmap(jacfwd(model))(variables).numpy()
    field_error = stress - exact
    shape_gradient_error = derivative - exact_jacobian
    reference_weights = envelope_weights(exact, TEST_LOAD_RATIOS)
    goal_reference = np.einsum("nlmp,nmpd->nld", reference_weights, exact_jacobian)
    goal_error = np.einsum("nlmp,nmpd->nld", reference_weights, shape_gradient_error)
    prediction = goal_reference + goal_error
    norm = np.linalg.norm(goal_reference, axis=-1) * np.linalg.norm(prediction, axis=-1)
    cosine = np.sum(goal_reference * prediction, axis=-1) / np.maximum(norm, 1.0e-20)
    peak_error = np.max(np.abs(stress.sum(axis=1)), axis=-1) - np.max(np.abs(exact.sum(axis=1)), axis=-1)
    return {"field_rmse_mpa": float(np.sqrt(np.mean(field_error**2))),
            "field_relative_l2": float(np.linalg.norm(field_error) / np.linalg.norm(exact)),
            "jacobian_relative_l2": float(np.linalg.norm(shape_gradient_error) / np.linalg.norm(exact_jacobian)),
            "envelope_jacobian_relative_l2": float(np.linalg.norm(goal_error) / np.linalg.norm(goal_reference)),
            "envelope_jacobian_mean_cosine": float(cosine.mean()),
            "combined_peak_rmse_mpa": float(np.sqrt(np.mean(peak_error**2))),
            "combined_peak_max_abs_mpa": float(np.max(np.abs(peak_error)))}
