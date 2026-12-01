"""Bayesian transfer of physical stress regions from two search grids to verification."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtri
from scipy.stats import qmc
import torch
from torch.nn import functional as F

from .multifidelity_data import LEVELS
from .neural_field import squared_equivalent, tensor
from .stress_regions import probe_sizes, region_slices, regions
from .target_surrogate import geometry_neighborhoods


def check_regional_archive(data, case, archive, target, hashes):
    """Bind the recovered fields to the exact label geometries, grids and load vertices."""
    sizes = probe_sizes(case, archive)
    components = 3 if case == "bracket" else 1
    n, loads = len(target["x"]), len(target["span_loads"])
    if any(str(data[key]) != expected for key, expected in hashes.items()):
        raise ValueError("The regional labels refer to different C/F/R archives.")
    expected = [float(archive["spacing"]), LEVELS[case][0], float(target["target_spacing"])]
    if not np.array_equal(data["grids_mm"], expected):
        raise ValueError("The regional labels use different search or verification mesh spacings.")
    if (not np.array_equal(data["x"], target["x"]) or not np.array_equal(data["loads"], target["span_loads"])
            or tuple(data["names"]) != regions(case)):
        raise ValueError("The regional labels use a different geometry set or physical probe layout.")
    for level in ("coarse", "fine", "target"):
        peaks = data[f"{level}_region_MPa"]
        if (peaks.shape != (n, loads, len(sizes)) or not np.isfinite(peaks).all() or np.any(peaks < 0.)
                or not np.allclose(peaks.max(axis=-1), target[f"{level}_peak"], atol=1.e-7, rtol=0.)):
            raise ValueError(f"The regional maxima do not recover the archived {level} peak.")
    for level in ("coarse", "fine"):
        fields = data[f"{level}_signed_standard_MPa"]
        if fields.shape != (n, target["span_loads"].shape[-1], sum(sizes) * components) or not np.isfinite(fields).all():
            raise ValueError(f"The regional archive contains incompatible {level} fields.")


def signed_peaks(combined, physical_slices, bracket):
    """Keep the load superposition and absolute value or von Mises maximum inside each region."""
    values = squared_equivalent(combined).clamp_min(1.e-24).sqrt() if bracket else combined.abs()
    return torch.stack([values[..., part].amax(dim=(-2, -1)) for part in physical_slices], dim=-1)


def _precision(a):
    ridge = 3. * np.eye(a.shape[1])
    ridge[0, 0] = 0.
    return a.T @ a + ridge


def _linear_fit(a, rhs):
    p = _precision(a)
    return p, cho_solve(cho_factor(p, lower=True), a.T @ rhs)


def _held_residual(design, values, omit):
    errors = []
    for i, leave in enumerate(omit):
        _, model = _linear_fit(design[~leave], values[~leave])
        errors.append(values[i] - design[i] @ model)
    return np.asarray(errors)


def _update(precision, weights, design, values):
    nearby = cho_factor(precision + design.T @ design, lower=True)
    posterior = weights + cho_solve(nearby, design.T @ (values - design @ weights))
    return tensor(posterior), tensor(np.linalg.cholesky(cho_solve(nearby, np.eye(len(weights)))))


@dataclass(frozen=True)
class SiteFit:
    centre: torch.Tensor
    scale: torch.Tensor
    precision: np.ndarray
    fine: np.ndarray
    innovation: np.ndarray
    coupling: np.ndarray
    fine_factor: torch.Tensor
    innovation_factor: torch.Tensor
    design_map: Callable | None = None


def conditional_fit(centre, scale, precision, weights, error, fine_width, design_map=None):
    """Calibrate the joint covariance and factor it into fine and verification terms."""
    cov = np.cov(error, rowvar=False)
    cov = .75 * cov + .25 * np.diag(np.diag(cov)) + .25 * np.eye(len(cov))
    ff = cov[:fine_width, :fine_width]
    fr = cov[:fine_width, fine_width:]
    coupling = np.linalg.solve(ff, fr)
    schur = cov[fine_width:, fine_width:] - fr.T @ coupling
    fine = weights[:, :fine_width]
    return SiteFit(centre, scale, precision, fine, weights[:, fine_width:] - fine @ coupling, coupling,
                   tensor(np.linalg.cholesky(ff)), tensor(np.linalg.cholesky(schur)), design_map)


def archived_coarse_fields(archive, data):
    """Use only coarse fields absent from initial training, in their archive order."""
    training = set(map(tuple, archive["x"][:int(archive["train_size"])]))
    return {tuple(x): field for x, field in zip(data["x"], data["coarse_signed_standard_MPa"], strict=True)
            if tuple(x) not in training}


class RegionalRanking:
    """Fit a matrix-normal bridge in neural geometry features and measured coarse site peaks."""

    def __init__(self, benchmark, case, archive, data, features, *, aggregate=False, warm_coarse=False,
                 mesh_pair=None):
        if aggregate and mesh_pair is not None:
            raise ValueError("The joint verification bridge requires the individual stress regions.")
        self.mesh_pair = mesh_pair
        self.bracket = benchmark.is_bracket
        self.layout = region_slices(probe_sizes(case, archive))
        self.features = features
        self.aggregate = aggregate
        self.loads = tensor(data["loads"])
        self.coarse_anchors = archived_coarse_fields(archive, data) if warm_coarse else {}
        self.fits, self.records = [], []
        x = tensor(data["x"])
        close = geometry_neighborhoods(benchmark, data["x"], float(data["grids_mm"][-1]))
        coarse_fields = tensor(data["coarse_signed_standard_MPa"])
        fine_fields = tensor(data["fine_signed_standard_MPa"])
        with torch.no_grad():
            for column, loads in enumerate(self.loads):
                targets = [tensor(data["target_region_MPa"][:, column])]
                if mesh_pair is not None:
                    targets.append(tensor(mesh_pair.secondary_labels[:, column]))
                self._fit(x, close, column, self.sites(loads @ coarse_fields), self.sites(loads @ fine_fields), targets)

    def coarse_posterior(self, model, observed):
        """Use the archived C fields once and prefer a live observation at an identical shape."""
        fields = {**self.coarse_anchors, **observed}
        return model.condition(list(fields), np.stack(list(fields.values())))

    def sites(self, combined):
        return signed_peaks(combined, self.layout, self.bracket)

    def coarse_peak(self, values):
        return values[..., :len(self.layout)].amax(dim=-1)

    def _response(self, peaks):
        return peaks.amax(dim=-1, keepdim=True) if self.aggregate else peaks

    def design(self, x, coarse, centre, scale):
        shape = torch.cat((torch.ones_like(x[:, :1]), x, .5 * self.features(x)), dim=-1)
        normalized = .7 * (coarse - centre) / scale
        if coarse.ndim == 3:
            shape = shape[:, None, :].expand(-1, coarse.shape[1], -1)
        return torch.cat((shape, normalized), dim=-1)

    def design_map(self, x, coarse, centre, scale, offsets, close):
        return None

    def design_for(self, x, coarse, fit):
        if fit.design_map is not None:
            return fit.design_map(x, coarse)
        return self.design(x, coarse, fit.centre, fit.scale)

    def _fit(self, x, close, column, coarse, fine, verification):
        centre = coarse.mean(dim=0)
        scale = coarse.std(dim=0, correction=0).clamp_min(1.)
        baseline = self._response(coarse)
        width = baseline.shape[-1]
        offsets = [self._response(v) - baseline for v in (fine, *verification)]
        y = torch.cat(offsets, dim=1).numpy()
        design_map = self.design_map(x, coarse, centre, scale, y, close)
        a = (self.design(x, coarse, centre, scale) if design_map is None else design_map(x, coarse)).numpy()
        p, weights = _linear_fit(a, y)
        errors = _held_residual(a, y, close)
        self.fits.append(conditional_fit(centre, scale, p, weights, errors, width, design_map))
        pairs_i, pairs_j = np.triu_indices(len(x), 1)
        diagnostics = []
        for m, target in enumerate(verification):
            columns = slice((m + 1) * width, (m + 2) * width)
            held = (baseline.numpy() + y[:, columns] - errors[:, columns]).max(axis=1)
            truth = target.amax(dim=1).numpy()
            d = truth[pairs_i] - truth[pairs_j]
            relevant = np.abs(d) >= 1.
            diagnostics.append({
                "held_region_max_rmse_mpa": float(np.sqrt(np.mean((truth - held)**2))),
                "held_peak_order_errors": int(np.sum(relevant & (d * (held[pairs_i] - held[pairs_j]) <= 0.))),
                "held_peak_order_pairs": int(relevant.sum()),
            })
        record = {"load_envelope": column, "verification_outputs": width, **diagnostics[0],
                  "median_omitted_geometry_count": float(np.median(close.sum(axis=1)))}
        if len(verification) > 1:
            record["paired_verification_outputs"] = len(verification) * width
            record["secondary_mesh_holdout"] = diagnostics[1]
        if design_map is not None:
            record["feature_map"] = design_map.settings
        self.records.append(record)

    def condition(self, column, x, coarse_signed, fine_signed, start_verified, *, limit=None):
        """Assimilate only measured F fields and the shared verified starting shape."""
        loads, fit = self.loads[column], self.fits[column]
        c, f = self.sites(loads @ tensor(coarse_signed)), self.sites(loads @ tensor(fine_signed))
        with torch.no_grad():
            a = self.design_for(tensor(x), c, fit).numpy()
        dc = (self._response(f) - self._response(c)).numpy()
        mesh_reference_peaks = None
        if self.mesh_pair is None:
            dr = (self._response(tensor(start_verified)[None]) - self._response(c[:1])).numpy()
        else:
            starts = tensor(self.mesh_pair.observed_start(column, x[0], start_verified))
            start_row = self.mesh_pair.starts[tuple(x[0])]
            mesh_reference_peaks = tensor(self.mesh_pair.reference(start_row, limit)[:, column])
            dr = (starts - c[0]).reshape(1, -1).numpy()
        wf, pf = _update(fit.precision, fit.fine, a, dc)
        we, pe = _update(fit.precision, fit.innovation, a[:1], dr - dc[:1] @ fit.coupling)
        return RegionalState(self, fit, wf, pf, we, pe, mesh_reference_peaks)


@dataclass(frozen=True)
class RegionalState:
    ranking: RegionalRanking
    fit: SiteFit
    fine_weights: torch.Tensor
    fine_parameter_factor: torch.Tensor
    rest_weights: torch.Tensor
    rest_parameter_factor: torch.Tensor
    mesh_reference_peaks: torch.Tensor | None = None

    def draws(self, seed, coarse_rank, *, exponent=5):
        rows, outputs = self.fine_weights.shape
        sites = max(len(self.ranking.layout), outputs)
        d = rows * sites
        # The two single-mesh aggregations retain the same normal draw bank.
        r_outputs = self.rest_weights.shape[-1]
        r_sites = max(sites, r_outputs)
        normals = tensor(ndtri(qmc.Sobol(coarse_rank + d + rows * r_sites,
                                       scramble=True, seed=seed + 35900).random_base2(exponent)))
        e_f = normals[:, coarse_rank:coarse_rank + d].reshape(len(normals), rows, sites)[..., :outputs]
        e_r = normals[:, coarse_rank + d:].reshape(len(normals), rows, r_sites)[..., :r_outputs]
        f = self.fine_weights + self.fine_parameter_factor @ e_f @ self.fit.fine_factor.T
        e = self.rest_weights + self.rest_parameter_factor @ e_r @ self.fit.innovation_factor.T
        correlation = tensor(self.fit.coupling)
        return normals[:, :coarse_rank], RegionalDraws(self, f @ correlation + e, e, correlation, f)


@dataclass(frozen=True)
class RegionalDraws:
    state: RegionalState
    free_weights: torch.Tensor
    rest_weights: torch.Tensor
    coupling: torch.Tensor
    fine_weights: torch.Tensor | None = None

    def _verification_baseline(self, coarse):
        if self.state.mesh_reference_peaks is None:
            return coarse
        return torch.cat((coarse, coarse), dim=-1)

    def _objective(self, field):
        start = self.state.mesh_reference_peaks
        if start is None:
            return field.amax(dim=-1)
        peaks = field.reshape(*field.shape[:-1], len(start), -1).amax(dim=-1)
        return start[0] + (peaks - start).amax(dim=-1)

    def verification(self, x, coarse, fine=None):
        ranker, template = self.state.ranking, self.state.fit
        if coarse.ndim == 2:
            coarse = coarse[:, None, :].expand(-1, len(self.free_weights), -1)
        phi = ranker.design_for(x, coarse, template)
        baseline = ranker._response(coarse)
        weights = self.free_weights if fine is None else self.rest_weights
        total = self._verification_baseline(baseline) + torch.einsum("nmd,mdr->nmr", phi, weights)
        if fine is not None:
            total = total + (ranker._response(fine)[:, None, :] - baseline) @ self.coupling
        return self._objective(total)


    def verification_given_coarse(self, x, coarse):
        """Evaluate every verification draw at each possible coarse observation."""
        ranker, template = self.state.ranking, self.state.fit
        phi = ranker.design_for(x, coarse, template)
        baseline = ranker._response(coarse)
        total = self._verification_baseline(baseline)[:, :, None, :] + torch.einsum("ncd,mdr->ncmr", phi, self.free_weights)
        return self._objective(total)

    def joint_fine_and_verification(self, x, coarse):
        """Return paired hypothetical fine-region observations and terminal peaks."""
        if self.fine_weights is None or coarse.ndim != 2:
            raise ValueError("Joint draws require a measured coarse regional field.")
        ranker = self.state.ranking
        design = ranker.design_for(x, coarse, self.state.fit)
        baseline = ranker._response(coarse)
        fine = baseline[:, None, :] + torch.einsum("nd,mdr->nmr", design, self.fine_weights)
        return fine.clamp_min(0.), self.verification(x, coarse)


class RegionalAcquisition:
    """Joint improvement of a candidate over already available promotion options."""

    def __init__(self, posterior, coarse_model, loads, verified, fine_x, coarse_signed, fine_signed, seed):
        self.posterior = posterior
        self.coarse_model = coarse_model
        self.loads = tensor(loads)
        self.rank = posterior.ranking
        self.coarse_samples, self.draws = posterior.draws(seed, len(coarse_model.field.modes))
        self.coarse_modes = (self.loads @ coarse_model.field.physical_modes).reshape(len(coarse_model.field.modes), -1)
        _, means = self.finalists(fine_x, coarse_signed, fine_signed, verified)
        means[0] = verified
        self.best_fine_index = int(means.argmin())
        self.incumbent = float(means[self.best_fine_index])
        self.pool_cutoff = tensor(self.incumbent)
        self.reserve_peak = None
        self.coarse_gap = None

    def finalists(self, x, coarse, fine, verified):
        with torch.no_grad():
            c, f = (self.rank.sites(self.loads @ tensor(v)) for v in (coarse, fine))
            values = self.draws.verification(tensor(x), c, f)
            return (verified - values).clamp_min(0.).mean(dim=1).numpy(), values.mean(dim=1).numpy()

    def set_pending(self, x, signed, reserve_peak=None, coarse_gap=None):
        with torch.no_grad():
            current = self._distribution(tensor(x), tensor(signed))[0]
            self.pool_cutoff = torch.minimum(tensor(self.incumbent), current.amin(dim=0))
        self.reserve_peak, self.coarse_gap = reserve_peak, coarse_gap

    def _coarse_sites(self, x, measured=None):
        if measured is None:
            field, sd = self.coarse_model.predict(x)
            base = self.loads @ field
            noise = (sd[:, None, :] * self.coarse_samples) @ self.coarse_modes
            combined = base[:, None] + noise.reshape(len(x), len(self.coarse_samples), *base.shape[1:])
        else:
            combined = self.loads @ measured
        return self.rank.sites(combined)

    def _distribution(self, x, measured=None):
        c = self._coarse_sites(x, measured)
        return self.draws.verification(x, c), self.rank.coarse_peak(c)

    def _gain(self, x, measured, smooth):
        values, coarse = self._distribution(x, measured)
        delta = self.pool_cutoff - values
        gain = F.softplus(delta / .35) if smooth else delta.clamp_min(0.)
        if self.reserve_peak is not None:
            headroom = self.reserve_peak - coarse - self.coarse_gap(x)[:, None]
            gate = (headroom / .35).sigmoid() if smooth else headroom > 0.
            gain = gain * gate
        return gain.mean(dim=1), values.mean(dim=1)

    def scores(self, candidates, measured=None):
        improvement, peaks = [], []
        with torch.no_grad():
            for i in range(0, len(candidates), 24):
                idx = slice(i, i + 24)
                c = None if measured is None else tensor(measured[idx])
                value, mean = self._gain(tensor(candidates[idx]), c, False)
                improvement.append(value.numpy())
                peaks.append(mean.numpy())
        return np.concatenate(improvement), np.concatenate(peaks)

    def value_and_gradient(self, x):
        x = tensor(x)[None].requires_grad_(True)
        loss = -self._gain(x, None, True)[0][0].clamp_min(1.e-30).log()
        derivative, = torch.autograd.grad(loss, x)
        return float(loss.detach()), derivative[0].numpy().copy()


class PromotionLookaheadAcquisition(RegionalAcquisition):
    """Score a new coarse trial by the value of the fine choice after observing its field."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_gain = tensor(0.)
        self.reservation_trigger = None

    def set_pending(self, x, signed, reserve_peak=None, coarse_gap=None, *, reservation_trigger=None):
        with torch.no_grad():
            values = self._distribution(tensor(x), tensor(signed))[0]
            self.pool_cutoff = torch.minimum(tensor(self.incumbent), values.amin(dim=0))
            self.pending_gain = (self.incumbent - values).clamp_min(0.).mean(dim=-1).amax()
        self.reserve_peak, self.coarse_gap = reserve_peak, coarse_gap
        self.reservation_trigger = reservation_trigger

    def _gain(self, x, measured, smooth):
        if measured is not None:
            return super()._gain(x, measured, smooth)
        coarse = self._coarse_sites(x)
        values = self.draws.verification_given_coarse(x, coarse)
        improvement = self.incumbent - values
        utility = (.35 * F.softplus(improvement / .35) if smooth else improvement.clamp_min(0.)).mean(dim=-1)
        advantage = utility - self.pending_gain
        margin = .35 * F.softplus(advantage / .35) if smooth else advantage.clamp_min(0.)

        if self.reservation_trigger is not None:
            headroom = self.reservation_trigger - coarse.amax(dim=-1) - self.coarse_gap(x)[:, None]
            gate = (headroom / .35).sigmoid() if smooth else (headroom > 0.).to(utility.dtype)
            available = self.pending_gain if self.reserve_peak is not None else self.pending_gain + margin
            score = gate * utility + (1. - gate) * available
        else:
            score = margin
        return score.mean(dim=-1), values.mean(dim=(-2, -1))
