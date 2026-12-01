"""Learn the verification peak error from observed coarse and fine load envelopes."""

from math import sqrt

import numpy as np
import torch

from ..iga_shape_opt.paired import Kernel, Kriging, trend_system
from ..iga_hatch_opt import flexible_geometry
from . import bracket_geometry
from .neural_field import tensor


def paired_loss(prediction, truth, weights):
    """Score ordering errors by verified loss, with a smaller contrast error term."""
    regret = np.where(prediction * truth < 0., np.abs(truth),
                      np.where(np.abs(prediction) <= 1.e-10, .5 * np.abs(truth), 0.))
    return float(weights @ (regret + .15 * np.abs(prediction - truth)))


def normal_improvement(gain, sigma):
    """Integrate the positive improvement over a conditional Gaussian residual."""
    z = gain / sigma.clamp_min(1.e-12)
    density = torch.exp(-.5 * z.square()) / sqrt(2. * np.pi)
    return (gain * torch.special.ndtr(z) + sigma * density).clamp_min(0.)


def paired_validation_weights(verified, feasible, pairs, decision_start=None):
    """Prioritize errors among geometries near the best feasible training stresses."""
    near = max(1., .25 * np.ptp(verified))
    weights = np.zeros(len(pairs))
    for mask in feasible:
        if mask.sum() < 2:
            continue
        retained = mask[pairs].all(axis=1)
        best = verified[mask].min()
        w = np.exp(-(verified[pairs[retained]].min(axis=1) - best) / near)
        weights[retained] += w / w.sum()
        if decision_start is not None:
            focused = (pairs[retained] >= decision_start).all(axis=1)
            if focused.any():
                # Three quarters of the weight goes to decision-region pairs when present.
                weights[np.flatnonzero(retained)[focused]] += 3. * w[focused] / w[focused].sum()
    if not weights.any():
        raise ValueError("The target archive needs at least two feasible labeled shapes per load.")
    return weights / weights.sum()


def geometry_neighborhoods(benchmark, x, spacing):
    """Remove shapes whose free boundaries move by less than one verification span."""
    t = np.linspace(0., 1., 33)
    if benchmark.is_bracket:
        paths = [np.concatenate([part.at(t)[0] for part in bracket_geometry.fillets(bracket_geometry.physical(z))])
                 for z in x]
    else:
        paths = [np.column_stack(flexible_geometry.arc(flexible_geometry.physical(z), t)[:2]) for z in x]
    curves = np.asarray(paths)
    distance = np.linalg.norm(curves[:, None] - curves[None, :], axis=-1).max(axis=-1)
    return distance <= spacing


def holdout_pair_prediction(design, y, kernel, pairs, neighborhoods=None):
    """Predict each pair using neither its labels nor geometrically close labels."""
    precision = trend_system(design, kernel)[-1]
    weighted = precision @ y
    if neighborhoods is None:
        blocks = precision[pairs[:, :, None], pairs[:, None, :]]
        errors = np.linalg.solve(blocks, weighted[pairs, None])[..., 0]
        return y[pairs] - errors
    predicted = np.empty((len(pairs), 2))
    solved = {}
    for i, pair in enumerate(pairs):
        omitted = np.flatnonzero(neighborhoods[pair].any(axis=0))
        key = tuple(omitted)
        if key not in solved:
            if len(y) - len(omitted) < 3:
                raise ValueError("Pair exclusion leaves fewer than three reference shapes.")
            block = precision[np.ix_(omitted, omitted)]
            solved[key] = y[omitted] - np.linalg.solve(block, weighted[omitted])
        predicted[i] = solved[key][np.searchsorted(omitted, pair)]
    return predicted


def select_kernel(design, observed_fine, verified, feasible, decision_start=None, neighborhoods=None):
    pairs = np.column_stack(np.triu_indices(len(design), k=1))
    weights = paired_validation_weights(verified, feasible, pairs, decision_start)
    y = verified - observed_fine
    true_gap = verified[pairs[:, 0]] - verified[pairs[:, 1]]
    fine_gap = observed_fine[pairs[:, 0]] - observed_fine[pairs[:, 1]]
    fallback = paired_loss(fine_gap, true_gap, weights)
    loss, config = fallback, (Kernel(1., .10), 0.)
    for length in (.55, 1., 1.7):
        for nugget in (.015, .10):
            kernel = Kernel(length, nugget)
            held = holdout_pair_prediction(design, y, kernel, pairs, neighborhoods)
            for fraction in (.5, 1.):
                estimated = fine_gap + fraction * (held[:, 0] - held[:, 1])
                score = paired_loss(estimated, true_gap, weights)
                if score < loss - 1.e-10:
                    loss, config = score, (kernel, fraction)
    kernel, fraction = config
    return kernel, fraction, {"fine_decision_loss_mpa": fallback, "decision_loss_mpa": loss,
                              "training_pairs": int(np.count_nonzero(weights))}


def calibrate_support(design, residual, kernel, fraction, decision_start, neighborhoods=None):
    """Estimate the support radius and upper residual slope on omitted geometries."""
    eligible = np.arange(len(design))[decision_start:] if decision_start is not None else np.arange(len(design))
    distances, held, offsets = [], [], []
    for i in eligible:
        keep = ~neighborhoods[i] if neighborhoods is not None else np.arange(len(design)) != i
        values = design[keep]
        model = Kriging(values, residual[keep], kernel)
        predicted, _ = model.predict(design[i:i + 1])
        distances.append(np.min(np.linalg.norm(values - design[i], axis=1)))
        held.append(predicted[0])
        offsets.append(model.centre[0])
    distance = np.asarray(distances)
    offset = np.asarray(offsets)
    radius = max(1.e-8, float(np.median(distance)))
    reach = np.maximum(0., distance / radius - 1.)
    retained = 1. / (1. + reach**2)
    error = residual[eligible] - (offset + fraction * retained * (np.asarray(held) - offset))
    slope = float(np.quantile(np.maximum(0., error) / np.maximum(distance, radius), .8))
    return {"radius": radius, "upper_error_slope_mpa": slope, "omitted_geometries": len(eligible)}


class TargetRanking:
    """Conditional Matérn residual in the measured trace and optional neural field features."""

    def __init__(self, benchmark, target, features=None, *, support_aware=False):
        count = int(target["train_size"])
        self.x = target["x"]
        self.coarse = target["coarse_peak"]
        self.fine = target["fine_peak"]
        self.verified = target["target_peak"]
        self.fine_center = tensor(self.fine.mean(axis=0))
        self.fine_scale = tensor(np.maximum(.5, self.fine.std(axis=0)))
        trace = self.fine - self.coarse
        self.trace_center = tensor(trace.mean(axis=0))
        self.trace_scale = tensor(np.maximum(.5, trace.std(axis=0)))
        self.features = features
        self.archives, self.config, self.records = [], [], []
        self.support = []
        paired_count = int(target.get("paired_train_size", count))
        decision_start = paired_count if paired_count < count else None
        neighborhoods = geometry_neighborhoods(benchmark, self.x, float(target["target_spacing"])) if support_aware else None
        for column, loads in enumerate(target["span_loads"]):
            select = [task for task in benchmark.tasks if np.array_equal(np.asarray(task.loads), loads)]
            feasible = [np.array([benchmark.margin(x, task) >= -1.e-8 for x in self.x]) for task in select]
            with torch.no_grad():
                design = self.design(tensor(self.x), tensor(self.coarse[:, column, None]),
                                     tensor(self.fine[:, column, None]), column)[:, 0].numpy()
            kernel, fraction, record = select_kernel(design, self.fine[:, column], self.verified[:, column],
                                                     feasible, decision_start, neighborhoods)
            self.archives.append(design)
            self.config.append((kernel, fraction))
            self.records.append({**record, "correction_fraction": fraction, "length": kernel.length,
                                 "nugget": kernel.nugget})
            if support_aware and fraction > 0.:
                prediction = self.verified[:, column] - self.fine[:, column]
                guard = calibrate_support(design, prediction, kernel, fraction, decision_start, neighborhoods)
            else:
                guard = None
            self.support.append(guard)
            if support_aware:
                self.records[-1]["support"] = guard
                self.records[-1]["median_geometries_omitted"] = float(np.median(neighborhoods.sum(axis=1)))

    def design(self, x, coarse, fine, column):
        shape = x / sqrt(x.shape[-1])
        if self.features is not None:
            learned = self.features(x)
            shape = torch.cat((shape, .5 * learned / sqrt(learned.shape[-1])), dim=-1)
        geometry = shape[:, None, :].expand(-1, fine.shape[1], -1)
        peak = (fine - self.fine_center[column]) / self.fine_scale[column]
        change = (fine - coarse - self.trace_center[column]) / self.trace_scale[column]
        return torch.cat((geometry, .5 * torch.stack((peak, change), dim=-1)), dim=-1)

    def condition(self, column, start, coarse, fine, verified):
        """Add the common verified start and freeze the archive-selected hyperparameters."""
        with torch.no_grad():
            state = self.design(tensor(np.asarray(start)[None]), tensor([[coarse]]),
                                tensor([[fine]]), column)[0].numpy()
        design = np.vstack((self.archives[column], state))
        delta = np.r_[self.verified[:, column] - self.fine[:, column], verified - fine]
        kernel, fraction = self.config[column]
        return TargetPosterior(self, column, Kriging(design, delta, kernel), fraction, self.support[column])


class TargetPosterior:
    def __init__(self, ranking, column, model, fraction, support=None):
        self.ranking, self.column, self.fraction = ranking, column, fraction
        self.design = tensor(model.values)
        self.inverse = tensor(model.inverse)
        self.precision_ones = tensor(model.ones_weights)
        self.trend_precision = model.trend_precision
        self.centre = float(model.centre[0])
        self.coefficients = tensor(model.coefficients[:, 0])
        self.residual_scale = sqrt(max(.01, float(model.variance)))
        self.length = model.kernel.length
        self.support = support if fraction > 0. else None

    def _predict(self, x, coarse, fine):
        if self.fraction == 0.:
            return fine + self.centre, torch.zeros_like(fine), None
        shape = self.ranking.design(x, coarse, fine, self.column)
        offset = shape[..., None, :] - self.design
        distances = offset.square().sum(dim=-1)
        radius = (5. * distances / self.length ** 2 + 1.e-16).sqrt()
        cross = (1. + radius + radius.square() / 3.) * (-radius).exp()
        mean = fine + self.centre + self.fraction * (cross @ self.coefficients)
        trend = (1. - cross @ self.precision_ones).square() / self.trend_precision
        var = (1. - ((cross @ self.inverse) * cross).sum(dim=-1) + trend).clamp_min(1.e-12)
        return mean, self.fraction * self.residual_scale * var.sqrt(), distances

    def predict(self, x, coarse, fine):
        mean, sigma, _ = self._predict(x, coarse, fine)
        return mean, sigma

    def decision(self, x, coarse, fine):
        mean, sigma, distances = self._predict(x, coarse, fine)
        if self.support is None:
            return mean, sigma
        distance = distances.amin(dim=-1).clamp_min(1.e-16).sqrt()
        radius = self.support["radius"]
        excess = (distance - radius).clamp_min(0.)
        retained = (1. + (excess / radius).square()).reciprocal()
        baseline = fine + self.centre
        penalty = self.support["upper_error_slope_mpa"] * excess
        return baseline + retained * (mean - baseline) + penalty, retained * sigma

    @torch.no_grad()
    def finalists(self, x, coarse, fine, verified_start):
        mean, sigma = self.decision(tensor(x), tensor(np.asarray(coarse)[:, None]), tensor(np.asarray(fine)[:, None]))
        ei = normal_improvement(verified_start - mean, sigma)
        return ei[:, 0].numpy(), mean[:, 0].numpy()
