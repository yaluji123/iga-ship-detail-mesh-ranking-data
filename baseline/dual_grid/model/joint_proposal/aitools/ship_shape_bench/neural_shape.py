"""Optimize ship details directly through a differentiable neural stress posterior."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import qmc

from ..iga_hatch_opt.__main__ import save_json
from .benchmark import Benchmark
from .kernel_regional import KernelRegionalRanking
from .mf_surrogate import CoarsePosterior, FineDiscrepancy, FinePosterior
from .multifidelity import INTERLEAVED, cached_reference, finish_search, next_vertex, search
from .multifidelity_data import LEVELS, digest, evaluate, load_archive, solver
from .paired_verification import MeshPair, PairedMeshKriging
from .profile_verification import ProfileLabels, ProfileRanking
from .promotion_rank import RankTrust, disagreement_votes
from .rank_feedback import RankFeedback
from .search import design_pool
from .surrogate import ArchiveModel, StressBasis

import torch
from torch.nn import functional as F

from .neural_field import peak_stress, tensor, train_fields
from .regional_verification import (PromotionLookaheadAcquisition, RegionalAcquisition, RegionalRanking,
                                    archived_coarse_fields, check_regional_archive)
from .span_surrogate import SpanGoal
from .stress_regions import recovered_region_peaks
from .target_data import TARGET_POINTS, TARGET_SPACING, read_target
from .target_surrogate import TargetRanking, normal_improvement


NEURAL = "neural_gradient"
POOL = "neural_pool"
NO_RANK = "neural_gradient_without_rank"
K_GRADIENT = "kriging_gradient"
ONLINE_TANGENT = "neural_gradient_online_tangents"
RANK_FIXED = "neural_rank_fixed"
RANK_FEEDBACK = "neural_rank_feedback"
RANK_CONTRAST = "neural_rank_contrast"
NEURAL_PEAK = "neural_peak_gradient"
K_PEAK = "kriging_peak_gradient"
FINE_PEAK = "neural_peak_fine"
NEURAL_SPAN = "neural_span"
NEURAL_ENSEMBLE = "neural_span_ensemble"
K_SPAN = "kriging_span"
NEURAL_TARGET = "neural_target"
K_TARGET = "kriging_target"
NEURAL_SUPPORT = "neural_support"
K_SUPPORT = "kriging_support"
NEURAL_PROMOTION_POOL = "neural_promotion_pool"
K_PROMOTION_POOL = "kriging_promotion_pool"
MESH_PROMOTION_POOL = "neural_mesh_transfer_promotion_pool"
TOE_PROMOTION_POOL = "neural_toe_competition_promotion_pool"
MESH_METHODS = (MESH_PROMOTION_POOL, TOE_PROMOTION_POOL)
REGIONAL_POOL = "neural_regional_promotion_pool"
AGGREGATE_POOL = "neural_aggregate_promotion_pool"
KERNEL_SHARED_COARSE = "regional_kernel_shared_coarse"
KERNEL_FULL = "regional_kernel"
KERNEL_REGIONAL_METHODS = (KERNEL_SHARED_COARSE, KERNEL_FULL)
REGIONAL_METHODS = (REGIONAL_POOL, AGGREGATE_POOL, *KERNEL_REGIONAL_METHODS)
POOL_METHODS = (K_PROMOTION_POOL, NEURAL_PROMOTION_POOL, *MESH_METHODS, *REGIONAL_METHODS)
SUPPORT_METHODS = (K_SUPPORT, NEURAL_SUPPORT, *POOL_METHODS)
TARGET_METHODS = (K_TARGET, NEURAL_TARGET, *SUPPORT_METHODS)
TARGET_CONTROLS = (K_SPAN, NEURAL_SPAN)
SPAN_NO_GAP = "neural_span_no_gap"
SPAN_PEAK = "neural_span_peak"
SPAN_METHODS = (*TARGET_CONTROLS, NEURAL_ENSEMBLE, SPAN_NO_GAP, SPAN_PEAK, *TARGET_METHODS)
METHODS = ("kriging_greedy", "kriging_lookahead", K_GRADIENT, POOL, NEURAL, NO_RANK)


class Acquisition:
    """Evaluate improvement after combining sampled signed stresses under the load vertices."""

    def __init__(self, benchmark, task, fields, incumbent, seed):
        self.is_bracket = benchmark.is_bracket
        self.loads = tensor(task.loads)
        self.coarse, self.delta = fields
        self.transfer = getattr(self.delta.field, "transfer", None)
        self.incumbent = incumbent
        total_rank = len(self.coarse.field.modes) + len(self.delta.field.modes)
        samples = tensor(ndtri(qmc.Sobol(total_rank, scramble=True, seed=seed + 10700).random_base2(5)))
        self.coarse_noise, self.delta_noise = samples.split((len(self.coarse.field.modes), len(self.delta.field.modes)), dim=1)
        self.coarse_modes = self.decoder(self.coarse)
        self.delta_modes = self.decoder(self.delta)

    def decoder(self, model):
        return (self.loads @ model.field.physical_modes).reshape(len(model.field.modes), -1)

    def transferred(self, x, coarse):
        return coarse if self.transfer is None else coarse + self.transfer(x, coarse)

    def transferred_peaks(self, x, measured, include_coarse):
        delta, uncertainty = self.delta.predict(x)
        predicted = self.loads @ delta
        fine_offset = (uncertainty[:, None, :] * self.delta_noise) @ self.delta_modes
        coarse = measured
        if coarse is None:
            coarse, coarse_uncertainty = self.coarse.predict(x)
            coarse_offset = (coarse_uncertainty[:, None, :] * self.coarse_noise) @ self.coarse_modes
            coarse_draws = (self.loads @ coarse)[:, None] + coarse_offset.reshape(len(x), len(self.coarse_noise), *predicted.shape[1:])
        else:
            coarse_draws = (self.loads @ coarse)[:, None]
        fine = self.transferred(x, coarse_draws) + predicted[:, None]
        fine = fine + fine_offset.reshape(len(x), len(self.delta_noise), *predicted.shape[1:])
        peak = peak_stress(fine, self.is_bracket)
        if include_coarse:
            return peak, peak_stress(coarse_draws, self.is_bracket)
        return peak

    def sampled_peaks(self, x, measured=None, *, include_coarse=False):
        if self.transfer is not None:
            return self.transferred_peaks(x, measured, include_coarse)
        delta, uncertainty = self.delta.predict(x)
        offset = (uncertainty[:, None, :] * self.delta_noise) @ self.delta_modes
        if measured is None:
            coarse, coarse_uncertainty = self.coarse.predict(x)
            coarse_offset = (coarse_uncertainty[:, None, :] * self.coarse_noise) @ self.coarse_modes
            offset = offset + coarse_offset
        else:
            coarse = measured
        mean = self.loads @ (coarse + delta)
        draws = mean[:, None] + offset.reshape(len(x), offset.shape[1], *mean.shape[1:])
        fine_peak = peak_stress(draws, self.is_bracket)
        if include_coarse:
            coarse_combined = self.loads @ coarse
            coarse_draws = coarse_combined[:, None]
            if measured is None:
                coarse_draws = coarse_draws + coarse_offset.reshape(len(x), offset.shape[1], *mean.shape[1:])
            return fine_peak, peak_stress(coarse_draws, self.is_bracket)
        return fine_peak

    def gains(self, x, measured=None):
        return self.incumbent - self.sampled_peaks(x, measured)

    def moments(self, x, measured=None):
        values = self.sampled_peaks(x, measured)
        return (self.incumbent - values).clamp_min(0.).mean(dim=1), values.mean(dim=1)

    def scores(self, candidates, measured=None):
        improvement, peak = [], []
        with torch.no_grad():
            for start in range(0, len(candidates), 24):
                b = slice(start, start + 24)
                observed = None if measured is None else tensor(measured[b])
                e, m = self.moments(tensor(candidates[b]), observed)
                improvement.append(e.numpy())
                peak.append(m.numpy())
        return np.concatenate(improvement), np.concatenate(peak)

    def value_and_gradient(self, x):
        variables = tensor(x)[None, :].requires_grad_(True)
        loss = self.smooth_score(variables)[0]
        gradient, = torch.autograd.grad(loss, variables)
        return float(loss.detach()), gradient[0].numpy().copy()

    def smooth_score(self, x):
        # Smoothing the positive part preserves a usable search gradient below the current best.
        smooth_gain = F.softplus(self.gains(x) / .35)
        return -smooth_gain.mean(dim=1).clamp_min(1.e-30).log()


class RankAcquisition(Acquisition):
    """Mix improvement estimates anchored by measured coarse and fine incumbent peaks."""

    def __init__(self, benchmark, task, fields, incumbent, seed, coarse_incumbent, corrected_weight):
        super().__init__(benchmark, task, fields, incumbent, seed)
        self.coarse_incumbent = coarse_incumbent
        self.corrected_weight = corrected_weight

    def branch_gains(self, x, measured=None):
        fine, coarse = self.sampled_peaks(x, measured, include_coarse=True)
        return self.incumbent - fine, self.coarse_incumbent - coarse

    def mix(self, corrected, coarse):
        return self.corrected_weight * corrected + (1. - self.corrected_weight) * coarse

    def moments(self, x, measured=None):
        corrected, coarse = self.branch_gains(x, measured)
        expected = self.mix(corrected.clamp_min(0.).mean(dim=1), coarse.clamp_min(0.).mean(dim=1))
        peak = self.incumbent - self.mix(corrected.mean(dim=1), coarse.mean(dim=1))
        return expected, peak

    def smooth_score(self, x):
        corrected, coarse = self.branch_gains(x)
        gain = self.mix(F.softplus(corrected / .35).mean(dim=1), F.softplus(coarse / .35).mean(dim=1))
        return -gain.clamp_min(1.e-30).log()

    def prequential(self, x, measured):
        with torch.no_grad():
            return tuple(float((v / 2.).sigmoid().mean()) for v in self.branch_gains(tensor(x), tensor(measured)))


class ContrastAcquisition(RankAcquisition):
    """Compare signed stress draws against a shared realization at the incumbent."""

    def __init__(self, benchmark, task, fields, incumbent, seed, coarse_incumbent, corrected_weight,
                 incumbent_x, incumbent_coarse_field):
        super().__init__(benchmark, task, fields, incumbent, seed, coarse_incumbent, corrected_weight)
        self.factor = torch.linalg.cholesky(self.delta.covariance)
        anchor = tensor(incumbent_x)[None]
        direction = self.delta.field.design(anchor) @ self.factor
        length = torch.linalg.vector_norm(direction)
        self.anchor_direction = direction / length
        coarse_size = len(self.coarse.field.modes)
        size = len(self.delta.field.modes)
        draws = tensor(ndtri(qmc.Sobol(coarse_size + 2 * size, scramble=True, seed=seed + 11700).random_base2(5)))
        self.coarse_noise, common, orthogonal = draws.split((coarse_size, size, size), dim=1)
        self.common_field_draws = (common * self.delta.field.noise) @ self.delta_modes
        self.orthogonal_field_draws = (orthogonal * self.delta.field.noise) @ self.delta_modes
        correction, _ = self.delta.predict(anchor)
        mean = self.loads @ (tensor(incumbent_coarse_field)[None] + correction)
        anchored_field = mean[:, None] + length * self.common_field_draws.reshape(1, len(draws), *mean.shape[1:])
        self.anchor_peaks = peak_stress(anchored_field, self.is_bracket)

    def branch_gains(self, x, measured=None):
        direction = self.delta.field.design(x) @ self.factor
        common_scale = (direction * self.anchor_direction).sum(dim=1, keepdim=True)
        orthogonal_scale = torch.linalg.vector_norm(direction - common_scale * self.anchor_direction, dim=1, keepdim=True)
        delta_offset = (common_scale[:, :, None] * self.common_field_draws
                        + orthogonal_scale[:, :, None] * self.orthogonal_field_draws)
        correction, _ = self.delta.predict(x)
        if measured is None:
            coarse, uncertainty = self.coarse.predict(x)
            coarse_offset = (uncertainty[:, None, :] * self.coarse_noise) @ self.coarse_modes
        else:
            coarse = measured
            coarse_offset = 0.
        combined = self.loads @ coarse
        leading = combined[:, None]
        if measured is None:
            leading = leading + coarse_offset.reshape(len(x), len(self.coarse_noise), *combined.shape[1:])
        corrected_draws = leading + (self.loads @ correction)[:, None]
        corrected_draws = corrected_draws + delta_offset.reshape(len(x), -1, *combined.shape[1:])
        return (self.anchor_peaks - peak_stress(corrected_draws, self.is_bracket),
                self.coarse_incumbent - peak_stress(leading, self.is_bracket))


class KrigingAcquisition(Acquisition):
    """Use the same continuous proposal search with a conventional stress posterior."""

    def value_and_gradient(self, x):
        step = 2.e-5
        axes = np.eye(len(x)) * step
        stencil = np.vstack((x, x + axes, x - axes))
        loss = self.smooth_score(tensor(stencil)).numpy()
        return float(loss[0]), (loss[1:1 + len(x)] - loss[1 + len(x):]) / (2. * step)


class SpanAcquisition(Acquisition):
    def __init__(self, benchmark, task, fields, incumbent, seed, gap):
        super().__init__(benchmark, task, fields, incumbent, seed)
        self.gap = gap

    def sampled_peaks(self, x, measured=None, *, include_coarse=False):
        regular = super().sampled_peaks(x, measured)
        return regular + self.gap(x, measured is not None)[:, None]

    @torch.no_grad()
    def central_peaks(self, x, measured):
        points = tensor(x)
        delta, _ = self.delta.predict(points)
        fixed = peak_stress(self.loads @ (tensor(measured) + delta), self.is_bracket)
        return (fixed + self.gap(points, True)).numpy()


class KrigingSpanAcquisition(SpanAcquisition, KrigingAcquisition):
    pass


class TargetSpanAcquisition(SpanAcquisition):
    """Integrate the verification discrepancy conditional on each signed field draw."""

    def __init__(self, benchmark, task, fields, incumbent, seed, gap, target):
        super().__init__(benchmark, task, fields, incumbent, seed, gap)
        self.target = target

    def verification_posterior(self, x, measured=None):
        fine, coarse = Acquisition.sampled_peaks(self, x, measured, include_coarse=True)
        f_gap, c_gap = self.gap(x, measured is not None, with_coarse=True)
        return self.target.decision(x, coarse + c_gap[:, None], fine + f_gap[:, None])

    def moments(self, x, measured=None):
        mean, sigma = self.verification_posterior(x, measured)
        return normal_improvement(self.incumbent - mean, sigma).mean(dim=1), mean.mean(dim=1)

    def smooth_score(self, x):
        mean, sigma = self.verification_posterior(x)
        # Smooth the local search without changing the actual infill score.
        width = (sigma.square() + .35 ** 2).sqrt()
        return -normal_improvement(self.incumbent - mean, width).mean(dim=1).clamp_min(1.e-30).log()


class KrigingTargetAcquisition(TargetSpanAcquisition, KrigingAcquisition):
    pass


class PromotionPoolAcquisition(Acquisition):
    """Evaluate a new coarse proposal relative to the shapes already awaiting promotion."""

    def __init__(self, benchmark, task, fields, incumbent, seed, gap, target, pending, measured, reserve_peak):
        super().__init__(benchmark, task, fields, incumbent, seed)
        self.gap, self.target, self.reserve_peak = gap, target, reserve_peak
        self.pending = tensor(pending)
        coarse_rank = len(self.coarse.field.modes)
        fine_rank = len(self.delta.field.modes)
        count = len(self.pending)
        samples = tensor(ndtri(qmc.Sobol(coarse_rank + (count + 1) * fine_rank,
                                        scramble=True, seed=seed + 17300).random_base2(5)))
        self.coarse_samples = samples[:, :coarse_rank]
        self.pending_samples = samples[:, coarse_rank:coarse_rank + count * fine_rank].reshape(len(samples), count, fine_rank)
        self.independent_samples = samples[:, -fine_rank:]

        with torch.no_grad():
            covariance = self.delta.mode_covariance(self.pending, self.pending)
            jitter = covariance.diagonal(dim1=-2, dim2=-1).amax(dim=-1).clamp_min(0.) * 1.e-10 + 1.e-14
            self.factor = torch.linalg.cholesky(covariance + jitter[:, None, None] * torch.eye(count, dtype=covariance.dtype))
            draws = torch.einsum("mij,sjm->ism", self.factor, self.pending_samples)
            discrepancy, _ = self.delta.predict(self.pending)
            coarse = (self.loads @ tensor(measured))[:, None]
            fine = self.transferred(self.pending, coarse) + (self.loads @ discrepancy)[:, None]
            fine = fine + (draws @ self.delta_modes).reshape(count, len(samples), *fine.shape[2:])
            _, mean, _ = self.verification(self.pending, coarse, fine, measured=True)
            self.pool_cutoff = torch.minimum(tensor(incumbent), mean.amin(dim=0))

    def verification(self, x, coarse, fine, *, measured):
        fine_gap, coarse_gap = self.gap(x, measured, with_coarse=True)
        c = peak_stress(coarse, self.is_bracket) + coarse_gap[:, None]
        f = peak_stress(fine, self.is_bracket) + fine_gap[:, None]
        if self.target is None:
            return c, f, torch.zeros_like(f)
        mean, sigma = self.target.decision(x, c, f)
        return c, mean, sigma

    def predictive_fields(self, x):
        discrepancy, sd_f = self.delta.predict(x)
        covariance = self.delta.mode_covariance(x, self.pending)
        weights = torch.linalg.solve_triangular(self.factor, covariance.transpose(-1, -2), upper=False)
        correlated = torch.einsum("mpn,spm->nsm", weights, self.pending_samples)
        variance = (sd_f.square() - weights.square().sum(dim=1).T).clamp_min(1.e-12)
        draws = correlated + variance.sqrt()[:, None, :] * self.independent_samples

        coarse, sd_c = self.coarse.predict(x)
        base = self.loads @ coarse
        coarse_draws = (sd_c[:, None, :] * self.coarse_samples) @ self.coarse_modes
        coarse_fields = base[:, None] + coarse_draws.reshape(len(x), len(self.coarse_samples), *base.shape[1:])
        fine_fields = (self.transferred(x, coarse_fields) + (self.loads @ discrepancy)[:, None]
                       + (draws @ self.delta_modes).reshape_as(coarse_fields))
        return self.verification(x, coarse_fields, fine_fields, measured=False)

    def moments(self, x, measured=None):
        coarse, mean, sigma = self.predictive_fields(x)
        gain = normal_improvement(self.pool_cutoff - mean, sigma)
        if self.reserve_peak is not None:
            gain = gain * (coarse < self.reserve_peak)
        return gain.mean(dim=1), mean.mean(dim=1)

    def smooth_score(self, x):
        coarse, mean, sigma = self.predictive_fields(x)
        advantage = self.pool_cutoff - mean
        if self.target is None:
            gain = F.softplus(advantage / .35)
        else:
            gain = normal_improvement(advantage, (sigma.square() + .35**2).sqrt())
        if self.reserve_peak is not None:
            gain = gain * ((self.reserve_peak - coarse) / .35).sigmoid()
        return -gain.mean(dim=1).clamp_min(1.e-30).log()


class KrigingPromotionPoolAcquisition(PromotionPoolAcquisition, KrigingAcquisition):
    pass


class EnsembleAcquisition(Acquisition):
    """Average improvement over conditional field draws from independent neural fits."""

    def __init__(self, members):
        self.members = tuple(members)
        self.incumbent = self.members[0].incumbent

    def sampled_peaks(self, x, measured=None, *, include_coarse=False):
        return torch.cat([member.sampled_peaks(x, measured) for member in self.members], dim=1)


class KrigingPosterior:
    def __init__(self, model, basis):
        self.model = model
        self.field = self
        self.modes = basis.components
        self.physical_modes = tensor(self.modes.reshape(len(self.modes), *basis.mean.shape) * basis.scale)

    def predict(self, x):
        mean, variance = self.model.predict(x.detach().numpy())
        return tensor(mean), tensor(np.sqrt(np.maximum(0., variance)))

    def mode_covariance(self, left, right):
        return tensor(self.model.mode_covariance(left.detach().numpy(), right.detach().numpy()))


def best_index(improvement, peak):
    return int(np.argmax(improvement) if np.max(improvement) > 1.e-8 else np.argmin(peak))


def refine_candidates(benchmark, task, acquisition, anchors, visited, radius):
    trial, iterations = [], 0
    for anchor in anchors:
        extent = min(radius, .24)
        bounds = list(zip(np.maximum(-1., anchor - extent), np.minimum(1., anchor + extent), strict=True))
        feasible = {"type": "ineq", "fun": lambda x: 100. * (benchmark.margin(x, task) - 2.e-9)}
        result = minimize(acquisition.value_and_gradient, anchor, jac=True, method="SLSQP", bounds=bounds,
                          constraints=feasible, options={"maxiter": 22, "ftol": 2.e-5})
        iterations += result.nit
        x = np.clip(result.x, -1., 1.)
        if np.isfinite(x).all() and benchmark.margin(x, task) >= -1.e-9:
            compared = np.vstack([visited, anchors, *[r[None, :] for r in trial]])
            if np.min(np.max(np.abs(compared - x), axis=1)) > 1.e-4:
                trial.append(x)
    return trial, iterations


def learned_search(benchmark, task, fields, solvers, pool, reference_cache, seed, name, *, dense_final=False,
                   span_goal=None, reserve_coarse_best=False, promotion_prior=None, ensemble=(),
                   target_ranking=None, regional_ranking=None, compare_target=False, excluded_geometries=(),
                   kriging_coarse_anchors=None, promotion_lookahead=False,
                   next_candidates=next_vertex, refine=refine_candidates, regional_acquisition_type=None):
    t0 = perf_counter()
    coarse, fine, events = {}, {}, []
    final_scores = {} if dense_final else None
    start = benchmark.feasible_start(task)
    start_key = tuple(start)
    radius = .42
    observed_tangents = []
    use_tangents = name == ONLINE_TANGENT
    feedback = RankFeedback(name != RANK_FIXED) if name in (RANK_FIXED, RANK_FEEDBACK, RANK_CONTRAST) else None
    kriging = name in (K_GRADIENT, K_PEAK, K_SPAN, K_TARGET, K_SUPPORT, K_PROMOTION_POOL)
    coarse_gap, fine_gap = {}, {}
    span_column = span_goal.column(task) if span_goal is not None else None
    if target_ranking is not None and name in SUPPORT_METHODS and target_ranking.config[span_column][1] == 0.:
        target_ranking = None
    trust = RankTrust(*promotion_prior) if promotion_prior is not None else None
    target, verified_start, verified_sites, scoring_start = None, None, None, None

    def regional_chooser():
        nonlocal verified_start, verified_sites, scoring_start
        if verified_sites is None:
            grid = solvers["R"]
            response = cached_reference(grid, reference_cache, start_key, TARGET_POINTS)
            verified_sites = recovered_region_peaks(grid, start, response, TARGET_POINTS, tensor(task.loads).numpy())
            verified_start = float(verified_sites.max())
            paired = regional_ranking.mesh_pair
            scoring_start = (verified_start if paired is None else paired.start_value(span_column, start, task.limit))
        rows = list(fine)
        cm = np.stack([coarse[k][0] for k in rows])
        fm = np.stack([fine[k][0] for k in rows])
        regional_state = regional_ranking.condition(span_column, rows, cm, fm, verified_sites, limit=task.limit)
        coarse_model = regional_ranking.coarse_posterior(fields[0], {k: v[0] for k, v in coarse.items()})
        acquisition_type = regional_acquisition_type or (
            PromotionLookaheadAcquisition if promotion_lookahead else RegionalAcquisition)
        return acquisition_type(regional_state, coarse_model, task.loads, scoring_start, rows, cm, fm, seed)

    for step, level in enumerate(INTERLEAVED):
        selection = {"kind": "shared_start"}
        probabilities = None
        promotion_comparison = None
        if not coarse or level == "F" and not fine:
            x = start
        else:
            fine_rows = list(fine)
            if regional_ranking is not None:
                chooser = regional_chooser()
                best = fine_rows[chooser.best_fine_index]
                selection["acquisition_reference"] = "regional_target"
            else:
                coarse_stress = np.stack([r[0] for r in coarse.values()])
                paired_delta = np.stack([fine[k][0] - coarse[k][0] for k in fine_rows])
                if kriging:
                    models, delta = fields
                    c_rows = list(coarse)
                    if kriging_coarse_anchors:
                        observations = {**kriging_coarse_anchors, **{k: v[0] for k, v in coarse.items()}}
                        c_rows = list(observations)
                        coarse_stress = np.stack(list(observations.values()))
                    posterior = (
                        KrigingPosterior(CoarsePosterior(models, c_rows, coarse_stress, 0.), delta.basis),
                        KrigingPosterior(FinePosterior(delta, fine_rows, paired_delta), delta.basis),
                    )
                    acquisition = KrigingAcquisition
                else:
                    tangents = np.stack(observed_tangents) if use_tangents else None
                    if fields[1].transfer is not None:
                        paired_coarse = tensor(np.stack([coarse[k][0] for k in fine_rows]))
                        with torch.no_grad():
                            paired_delta = paired_delta - fields[1].transfer(tensor(fine_rows), paired_coarse).numpy()
                    posterior = (fields[0].condition(list(coarse), coarse_stress, tangents),
                                 fields[1].condition(fine_rows, paired_delta))
                    acquisition = Acquisition
                best = min(fine, key=lambda k: fine[k][1])
                if target_ranking is not None:
                    if target is None:
                        response = cached_reference(solvers["R"], reference_cache, start_key, TARGET_POINTS)
                        verified_start = float(span_goal.peaks(response.recovered_stress)[span_column])
                        args = (span_column, start, coarse[start_key][1], fine[start_key][1], verified_start)
                        if isinstance(target_ranking,PairedMeshKriging):
                            scoring_start = target_ranking.paired.start_value(span_column, start, task.limit)
                            target = target_ranking.condition(*args, limit=task.limit)
                        else:
                            scoring_start = verified_start
                            target = target_ranking.condition(*args)
                    _, candidate_means = target.finalists(fine_rows, [coarse[k][1] for k in fine_rows],
                                                         [fine[k][1] for k in fine_rows], scoring_start)
                    candidate_means[0] = scoring_start
                    leader = int(candidate_means.argmin())
                    best = fine_rows[leader]
                    gap = span_goal.condition(coarse_gap, fine_gap, span_column)
                    acquisition = KrigingTargetAcquisition if kriging else TargetSpanAcquisition
                    chooser = acquisition(benchmark, task, posterior, candidate_means[leader], seed, gap, target)
                    selection["acquisition_reference"] = "support_target" if name in SUPPORT_METHODS else "target"
                elif span_goal is not None:
                    acquisition = KrigingSpanAcquisition if kriging else SpanAcquisition
                    gap = span_goal.condition(coarse_gap, fine_gap, span_column)
                    chooser = acquisition(benchmark, task, posterior, fine[best][1], seed, gap)
                    if ensemble:
                        members = [chooser]
                        for (coarse_field, fine_field), member_span in ensemble:
                            member_posterior = (coarse_field.condition(list(coarse), coarse_stress),
                                                fine_field.condition(fine_rows, paired_delta))
                            member_gap = member_span.condition(coarse_gap, fine_gap, span_column)
                            members.append(SpanAcquisition(benchmark, task, member_posterior, fine[best][1],
                                                           seed, member_gap))
                        chooser = EnsembleAcquisition(members)
                elif feedback is None:
                    chooser = acquisition(benchmark, task, posterior, fine[best][1], seed)
                elif name == RANK_CONTRAST:
                    chooser = ContrastAcquisition(benchmark, task, posterior, fine[best][1], seed,
                                                  coarse[best][1], feedback.corrected_weight, best, coarse[best][0])
                else:
                    chooser = RankAcquisition(benchmark, task, posterior, fine[best][1], seed,
                                              coarse[best][1], feedback.corrected_weight)
            if feedback is not None:
                selection["corrected_weight_before"] = feedback.corrected_weight
            label = "kriging" if kriging else "kernel" if name in KERNEL_REGIONAL_METHODS else "neural"
            if level == "F":
                eligible = [key for key in coarse if key not in fine]
                reserved = False
                if reserve_coarse_best and step == len(INTERLEAVED) - 1:
                    coarse_best = min(coarse, key=lambda key: coarse[key][1])
                    if coarse_best not in fine:
                        eligible = [coarse_best]
                        reserved = True
                choices = np.asarray(eligible)
                ei, mean = chooser.scores(choices, np.stack([coarse[k][0] for k in eligible]))
                if getattr(chooser, "promotion_diagnostics", None) is not None:
                    selection["regional_promotion"] = chooser.promotion_diagnostics
                count = len(choices)
                selection["kind"] = "reserved_coarse_best" if reserved else f"{label}_fine_expected_improvement"
            else:
                if name in POOL_METHODS:
                    pending = [key for key in coarse if key not in fine]
                    reserve_peak = None
                    coarse_best = min(coarse, key=lambda key: coarse[key][1])
                    if reserve_coarse_best and step == len(INTERLEAVED) - 2 and coarse_best in pending:
                        pending = [coarse_best]
                        reserve_peak = coarse[coarse_best][1]
                    if pending:
                        measured = np.stack([coarse[k][0] for k in pending])
                        if regional_ranking is not None:
                            reservation_trigger = None
                            if promotion_lookahead and reserve_coarse_best and step == len(INTERLEAVED) - 2:
                                reservation_trigger = coarse[coarse_best][1]
                            has_gate = reserve_peak is not None or reservation_trigger is not None
                            reserve_gap = span_goal.condition(coarse_gap, fine_gap, span_column) if has_gate else None
                            coarse_envelope_gap = None if reserve_gap is None else lambda x: reserve_gap(x, False, with_coarse=True)[1]
                            if promotion_lookahead:
                                chooser.set_pending(pending, measured, reserve_peak, coarse_envelope_gap,
                                                    reservation_trigger=reservation_trigger)
                                selection["pending_fine_value_mpa"] = float(chooser.pending_gain)
                                selection["reservation_trigger_mpa"] = reservation_trigger
                            else:
                                chooser.set_pending(pending, measured, reserve_peak, coarse_envelope_gap)
                        else:
                            acquisition = KrigingPromotionPoolAcquisition if kriging else PromotionPoolAcquisition
                            chooser = acquisition(benchmark, task, posterior, chooser.incumbent, seed, gap, target,
                                                  pending, measured, reserve_peak)
                        selection["proposal_reference"] = "promotion_pool"
                        selection["pool_geometries"] = [list(key) for key in pending]
                        selection["mean_pool_cutoff_mpa"] = float(chooser.pool_cutoff.mean())
                        selection["coarse_reserve_peak_mpa"] = reserve_peak
                visited = [*coarse, *excluded_geometries]
                choices = next_candidates(benchmark, task, pool, visited, best, radius, seed, len(coarse))
                ei, mean = chooser.scores(choices)
                count = len(choices)
                if name != POOL:
                    anchor_ids = dict.fromkeys((best_index(ei, mean), int(mean.argmin())))
                    anchors = np.vstack((choices[list(anchor_ids)], np.asarray(best)))
                    proposals, iterations = refine(benchmark, task, chooser, anchors, visited, radius)
                    selection.update({"gradient_proposals": len(proposals), "gradient_iterations": iterations})
                    if proposals:
                        additional = np.stack(proposals)
                        a_ei, a_mean = chooser.scores(additional)
                        choices = np.vstack((choices, additional))
                        ei, mean = np.r_[ei, a_ei], np.r_[mean, a_mean]
                selection["kind"] = f"{label}_coarse_expected_improvement"
                if promotion_lookahead:
                    selection["coarse_acquisition"] = "fine_promotion_lookahead"
            index = best_index(ei, mean)
            if trust is not None and level == "F":
                observed = np.array([coarse[k][1] for k in eligible])
                predicted = chooser.central_peaks(choices, np.stack([coarse[k][0] for k in eligible]))
                if not reserved:
                    ranks = trust.scores(observed, predicted)
                    tied = np.flatnonzero(np.isclose(ranks, ranks.min(), atol=1.e-10, rtol=0.))
                    index = int(tied[best_index(ei[tied], mean[tied])])
                    selection.update({"kind": f"{label}_calibrated_promotion",
                                      "promotion_scores": ranks.tolist()})
                prior_coarse = np.array([coarse[k][1] for k in fine_rows])
                prior_predicted = chooser.central_peaks(fine_rows, np.stack([coarse[k][0] for k in fine_rows]))
                prior_fine = np.array([fine[k][1] for k in fine_rows])
                promotion_comparison = prior_fine, observed[index] - prior_coarse, predicted[index] - prior_predicted
                selection.update({"promotion_weight_before": trust.corrected_weight,
                                  "eligible_coarse_peak_mpa": observed.tolist(),
                                  "eligible_central_fine_peak_mpa": predicted.tolist(),
                                  "promotion_choice_index": int(index)})
            selection.update({"expected_improvement_mpa": float(ei[index]), "predicted_peak_mpa": float(mean[index]),
                              "candidate_pool_size": count, "used_continuous_proposal": index >= count})
            x = choices[index]
            if level == "F" and feedback is not None:
                incumbent_before = fine[best][1]
                probabilities = chooser.prequential(x[None], coarse[tuple(x)][0][None])
        key = tuple(x)
        history = coarse if level == "C" else fine
        if key in history or benchmark.margin(x, task) < -1.e-8 or (level == "F" and key not in coarse):
            raise ArithmeticError("The proposed geometry would invalidate the matched IGA budget.")
        response, balance = evaluate(solvers[level], x, tangents=use_tangents and level == "C",
                                     dense_recovery=dense_final and level == "F",
                                     span_points=span_goal.points if span_goal is not None else None)
        if use_tangents and level == "C":
            observed_tangents.append(response.jacobian)
            selection["coarse_tangent_directions"] = benchmark.dimension
        value = float(benchmark.objective(response.stress, task))
        if span_goal is not None:
            peaks, misses = span_goal.observe(response)
            selection["regular_peak_mpa"] = value
            selection["sampling_gap_mpa"] = float(misses[span_column])
            value = float(peaks[span_column])
            (coarse_gap if level == "C" else fine_gap)[key] = misses
        if probabilities is not None:
            fine_gain = incumbent_before - value
            updated = feedback.observe(fine_gain, *probabilities)
            selection.update({"fine_gain_observed_mpa": fine_gain, "corrected_improvement_probability": probabilities[0],
                              "coarse_improvement_probability": probabilities[1], "rank_feedback_applied": updated,
                              "corrected_weight_after": feedback.corrected_weight})
        if promotion_comparison is not None:
            prior_fine, coarse_difference, predicted_difference = promotion_comparison
            votes, conflicts = disagreement_votes(value - prior_fine, coarse_difference, predicted_difference)
            selection.update({"promotion_votes": trust.add(votes, cap=1.),
                              "promotion_conflicts": conflicts,
                              "promotion_weight_after": trust.corrected_weight})
        if level == "F" and fine:
            radius = min(.75, radius * 1.15) if value < min(r[1] for r in fine.values()) else max(.07, radius * .83)
        history[key] = (response.stress, value)
        event = {"level": level, "normalized": list(key), "peak_mpa": value,
                 "geometry_ratio": benchmark.geometry_ratio(key), "equilibrium_error": balance,
                 "iga_seconds": response.seconds, "selection": selection}
        if dense_final and level == "F":
            final_scores[key] = float(benchmark.objective(response.recovered_stress, task))
            event["dense_peak_mpa"] = final_scores[key]
        events.append(event)
    finalist, recommendation = None, None
    if compare_target:
        choices = [key for key in fine if key != start_key]
        observed = [fine[key][1] for key in choices]
        if regional_ranking is not None or target is not None:
            if regional_ranking is not None:
                cm = np.stack([coarse[k][0] for k in choices])
                fm = np.stack([fine[k][0] for k in choices])
                gains, means = regional_chooser().finalists(choices, cm, fm, scoring_start)
            else:
                observed_coarse = [coarse[key][1] for key in choices]
                gains, means = target.finalists(choices, observed_coarse, observed, scoring_start)
            finalist = choices[best_index(gains, means)]
            recommendation = [{"normalized": list(key), "fine_peak_mpa": f, "target_mean_mpa": float(mu),
                               "expected_verified_improvement_mpa": float(gain)}
                              for key, f, mu, gain in zip(choices, observed, means, gains, strict=True)]
            if target is not None and target.support is not None:
                with torch.no_grad():
                    predicted, _ = target.predict(tensor(choices), tensor(np.asarray(observed_coarse)[:, None]),
                                                  tensor(np.asarray(observed)[:, None]))
                for row, raw_mean in zip(recommendation, predicted[:, 0], strict=True):
                    row["target_decision_mean_mpa"] = row["target_mean_mpa"]
                    row["target_mean_mpa"] = float(raw_mean)
        else:
            finalist = choices[int(np.argmin(observed))]
    result = finish_search(benchmark, task, solvers, reference_cache, start, coarse, fine, events, INTERLEAVED,
                           name, perf_counter() - t0, final_scores=final_scores, finalist=finalist,
                           span_points=TARGET_POINTS if span_goal is not None else None)
    if compare_target:
        result["verification_calls"] = {"shared_start": 1, "finalist": 1}
        learned_finalist = target is not None or regional_ranking is not None
        result["final_selection"] = "target_expected_improvement" if learned_finalist else "measured_fine"
        result["target_recommendation"] = recommendation
        result["fine_min_peak_mpa"] = min(value[1] for value in fine.values())
    return result


def fit_kriging(archive, paired, fields):
    model = fields[0].model
    basis = StressBasis(model.mean.numpy(), model.scale.numpy(), model.modes.numpy())
    c, f = slice(0, int(archive["train_size"])), slice(0, int(paired["train_size"]))
    coarse = ArchiveModel("kriging", archive["x"][c], archive["stress"][c], basis)
    delta = FineDiscrepancy(basis, paired["x"][f], paired["coarse"][f], paired["fine"][f])
    return [coarse], delta


def calibrate_promotion(benchmark, archive, paired, coarse_field, tasks, methods, seed):
    """Compare pairs of feasible shapes jointly withheld from each fine fit."""
    count = int(paired["train_size"])
    x = paired["x"][:count]
    coarse = paired["coarse"][:count]
    low, high = paired["coarse_span_peak"][:count], paired["fine_span_peak"][:count]
    feasible = {task.name: np.array([benchmark.margin(p, task) >= -1.e-8 for p in x]) for task in tasks}
    records = {name: {task.name: {"votes": np.zeros(2), "disagreements": 0} for task in tasks} for name in methods}
    fine_arrays = ("x", "coarse", "fine", "coarse_span_peak", "fine_span_peak")
    for fold in range(3):
        excluded = np.arange(count) % 3 == fold
        included = ~excluded
        training = {**paired, **{name: paired[name][:count][included] for name in fine_arrays},
                    "train_size": int(included.sum())}
        neural_fields = (coarse_field, None)
        if NEURAL_SPAN in methods:
            neural_fields = train_fields(benchmark, archive, training, seed, shared_coarse=coarse_field)[:2]
        for name in methods:
            kriging = name == K_SPAN
            span = SpanGoal(archive, training, neural_fields, kriging=kriging, is_bracket=benchmark.is_bracket)
            nodes = x[excluded]
            with torch.no_grad():
                if kriging:
                    _, delta = fit_kriging(archive, training, neural_fields)
                    field_delta, _ = FinePosterior(delta, [], np.array([])).predict(nodes)
                    gap_delta, _ = span.delta.model.predict(nodes)
                else:
                    field_delta = neural_fields[1].model(tensor(nodes)).numpy()
                    linear = span.delta.condition(nodes[:0], low[:0])
                    gap_delta = linear(tensor(nodes)).numpy()
            fixed_peak = np.stack([span.peaks(row) for row in coarse[excluded] + field_delta])
            coarse_gap = low[excluded] - np.stack([span.peaks(row) for row in coarse[excluded]])
            estimated = fixed_peak + np.maximum(0., coarse_gap + gap_delta)
            for task in tasks:
                i, j = np.triu_indices(len(nodes), 1)
                active = feasible[task.name][excluded]
                i, j = i[active[i] & active[j]], j[active[i] & active[j]]
                column = span.column(task)
                truth, measured = high[excluded, column], low[excluded, column]
                prediction = estimated[:, column]
                votes, conflicts = disagreement_votes(truth[i] - truth[j], measured[i] - measured[j],
                                                       prediction[i] - prediction[j])
                record = records[name][task.name]
                record["votes"] += votes
                record["disagreements"] += conflicts
    for task_records in records.values():
        for record in task_records.values():
            trust = RankTrust()
            record["votes"] = trust.add(record["votes"], cap=4.)
            record["prior"] = [trust.coarse, trust.corrected]
    return records


def paired_validation(benchmark, paired, fields, kriging):
    rows = slice(int(paired["train_size"]), None)
    x, coarse, fine = paired["x"][rows], paired["coarse"][rows], paired["fine"][rows]
    if not len(x):
        return {}
    predict = {"coarse": coarse}
    with torch.no_grad():
        for use_rank, (_, correction) in fields.items():
            label = "neural_rank" if use_rank else "neural_stress"
            estimate = tensor(coarse) + correction.model(tensor(x))
            if correction.transfer is not None:
                estimate = estimate + correction.transfer(tensor(x), tensor(coarse))
            predict[label] = estimate.numpy()
    if kriging is not None:
        correction = FinePosterior(kriging[1], [], np.array([]))
        predict["field_kriging"] = coarse + correction.predict(x)[0]
    tasks = {task.loads: task for task in benchmark.tasks}.values()
    i, j = np.triu_indices(len(x), 1)
    separated, errors = 0, dict.fromkeys(predict, 0)
    for task in tasks:
        true_peak = benchmark.objective(fine, task)
        gap = true_peak[i] - true_peak[j]
        active = np.abs(gap) >= 1.
        separated += int(active.sum())
        for name, field in predict.items():
            peak = benchmark.objective(field, task)
            errors[name] += int(np.sum(active & ((peak[i] - peak[j]) * gap <= 0.)))
    return {"geometry_count": len(x), "eligible_pairs_across_loads": separated,
            "order_errors": errors, "field_rmse_mpa": {k: float(np.sqrt(np.mean((f - fine)**2))) for k, f in predict.items()}}


def run(args):
    torch.set_num_threads(1)
    training_seed = args.seed if args.training_seed is None else args.training_seed
    archive, paired = load_archive(args.archive), load_archive(args.paired)
    fine_h, reference_h = LEVELS[args.case]
    if str(paired["case"]) != args.case or str(paired["source_hash"]) != digest(args.archive):
        raise ValueError("Use the paired field archive made from this exact coarse archive.")
    if float(paired["fine_spacing"]) != fine_h:
        raise ValueError("The paired field archive uses an incompatible fine spacing.")
    target_data = None
    if args.target_archive is not None:
        target_data = read_target(args.target_archive, args.case, args.archive, args.paired, paired)
        reference_h = float(target_data["target_spacing"])
    benchmark = Benchmark(args.case, archive)
    tasks = [task for task in benchmark.tasks if not args.task or task.name in args.task]
    if not tasks or args.task and len(tasks) != len(set(args.task)):
        raise ValueError("Select tasks belonging to the named case.")
    solvers = {"C": solver(args.case, archive, float(archive["spacing"])),
               "F": solver(args.case, archive, fine_h), "R": solver(args.case, archive, reference_h, dense=True)}
    methods = args.method or METHODS
    span_methods = [m for m in methods if m in SPAN_METHODS]
    if span_methods and ("span_points" not in archive or "fine_span_peak" not in paired):
        raise ValueError("Use interval-recovered archives for interval peak optimization.")
    fields = {}
    offline = {}
    regular_methods = [name for name in methods if name not in (NEURAL_PEAK, K_PEAK)]
    for use_rank in sorted({name != NO_RANK for name in regular_methods}, reverse=True):
        coarse, discrepancy, training = train_fields(benchmark, archive, paired, training_seed, use_rank=use_rank)
        fields[use_rank] = coarse, discrepancy
        offline["with_peak_rank" if use_rank else "without_peak_rank"] = training
    use_kriging = any(m.startswith("kriging") or m == KERNEL_FULL for m in regular_methods)
    kriging = fit_kriging(archive, paired, fields[True]) if use_kriging else None
    peak_fields, peak_kriging = None, None
    if any(name in (NEURAL_PEAK, K_PEAK) for name in methods):
        coarse, discrepancy, training = train_fields(benchmark, archive, paired, training_seed, peak_aware=True)
        peak_fields = coarse, discrepancy
        offline["peak_aware"] = training
        if K_PEAK in methods:
            peak_kriging = fit_kriging(archive, paired, peak_fields)
    fine_peak_fields = None
    if any(m in (FINE_PEAK, SPAN_PEAK) for m in methods):
        coarse, discrepancy, training = train_fields(benchmark, archive, paired, training_seed, peak_aware=True,
                                                      shared_coarse=fields[True][0])
        fine_peak_fields = coarse, discrepancy
        offline["fine_peak_aware"] = training
    mesh_fields = {}
    for method in MESH_METHODS:
        if method in methods:
            coarse, discrepancy, training = train_fields(benchmark, archive, paired, training_seed,
                                                          shared_coarse=fields[True][0], mesh_transfer=True,
                                                          toe_competition=method == TOE_PROMOTION_POOL)
            mesh_fields[method] = coarse, discrepancy
            offline[method] = training
    span_fields = {SPAN_PEAK: fine_peak_fields, **mesh_fields}
    span = {m: SpanGoal(archive, paired, span_fields.get(m, fields[True]),
                        kriging=m in (K_SPAN, K_TARGET, K_SUPPORT, K_PROMOTION_POOL, KERNEL_FULL), learn=m != SPAN_NO_GAP,
                        is_bracket=benchmark.is_bracket)
            for m in span_methods}
    ensemble_seeds, ensemble = [], []
    if NEURAL_ENSEMBLE in methods:
        ensemble_seeds = [training_seed + i * 104729 for i in range(3)]
        offline["ensemble_additional_members"] = []
        for seed in ensemble_seeds[1:]:
            coarse, discrepancy, training = train_fields(benchmark, archive, paired, seed)
            pair = coarse, discrepancy
            ensemble.append((pair, SpanGoal(archive, paired, pair, is_bracket=benchmark.is_bracket)))
            offline["ensemble_additional_members"].append(training)
    out = {"case": args.case, "seed": args.seed, "training_seed": training_seed, "offline_training": offline,
           "coarse_training_shapes": int(archive["train_size"]), "fine_training_shapes": int(paired["train_size"]),
           "signed_observation_components_per_load": archive["stress"].shape[-1],
           "source_sha256": digest(args.archive), "paired_sha256": digest(args.paired), "tasks": []}
    if span:
        out["interval_samples"] = int(archive["span_points"])
    if ensemble:
        out["ensemble_training_seeds"] = ensemble_seeds
    rankers, regional_rankers = {}, {}
    mesh_pair, profile = None, None
    kriging_coarse_anchors = None
    excluded_geometries = ()
    if target_data is not None:
        excluded_geometries = tuple(map(tuple, target_data["x"]))
        if args.exclude_target_archive is not None:
            comparison = read_target(args.exclude_target_archive, args.case, args.archive, args.paired, paired)
            excluded_geometries = tuple(sorted(set(excluded_geometries).union(map(tuple, comparison["x"]))))
            out["excluded_target_archive_sha256"] = digest(args.exclude_target_archive)
            out["excluded_training_geometry_count"] = len(excluded_geometries)
        if any(name in KERNEL_REGIONAL_METHODS for name in methods):
            seen = set(excluded_geometries)
            for bank in (archive, paired):
                seen.update(map(tuple, bank["x"]))
            excluded_geometries = tuple(sorted(seen))
            out["excluded_training_geometry_count"] = len(excluded_geometries)
        t0 = perf_counter()
        active_regional = [name for name in methods if name in REGIONAL_METHODS]
        if active_regional or args.warm_kriging_from_archive or args.paired_verification is not None:
            data = load_archive(args.regional_labels)
            check_regional_archive(data, args.case, archive, target_data,
                                   {"source_sha256": digest(args.archive), "paired_sha256": digest(args.paired),
                                    "verification_sha256": digest(args.target_archive)})
            labels_hash = digest(args.regional_labels)
            if args.paired_verification is not None:
                mesh_pair = MeshPair(load_archive(args.paired_verification), data, labels_hash, benchmark,
                                     competitive=args.competitive_verification_reference)
                out["paired_verification_sha256"] = digest(args.paired_verification)
                out["paired_verification_grids_mm"] = mesh_pair.grids.tolist()
                out["paired_verification_objective"] = ("worst_regret_from_feasible_archive_minima" if mesh_pair.references
                                                        else "worst_peak_change_from_shared_mesh_starts")
            if args.profile_verification is not None:
                profile = ProfileLabels(load_archive(args.profile_verification), data, labels_hash, benchmark)
                out["profile_verification_sha256"] = digest(args.profile_verification)
                out["profile_verification_region"] = str(data["names"][profile.site])
                out["profile_verification_stations"] = profile.stations.tolist()
            features = fields[True][1].features if active_regional else None
            for name in active_regional:
                if name in KERNEL_REGIONAL_METHODS:
                    regional_rankers[name] = KernelRegionalRanking(
                        benchmark, args.case, archive, data, warm_coarse=args.warm_coarse_from_archive,
                        coarse_kriging=kriging[0][0] if name == KERNEL_FULL else None)
                elif profile is not None and name == REGIONAL_POOL:
                    regional_rankers[name] = ProfileRanking(benchmark, args.case, archive, data, features, profile,
                                                            warm_coarse=args.warm_coarse_from_archive)
                else:
                    regional_rankers[name] = RegionalRanking(benchmark, args.case, archive, data, features,
                                                             aggregate=name == AGGREGATE_POOL,
                                                             warm_coarse=args.warm_coarse_from_archive,
                                                             mesh_pair=mesh_pair)
            out["regional_labels_sha256"] = labels_hash
            if active_regional:
                out["regional_coarse_anchors"] = {m: len(model.coarse_anchors) for m, model in regional_rankers.items()}
                out["regional_rank_fit"] = {name: ranker.records for name, ranker in regional_rankers.items()}
                out["regional_acquisition"] = "joint_coefficients_after_conditioning_fine"
                if args.regional_promotion_lookahead:
                    out["regional_coarse_acquisition"] = "fine_promotion_lookahead"
            if args.warm_kriging_from_archive:
                kriging_coarse_anchors = archived_coarse_fields(archive, data)
                out["kriging_coarse_anchors"] = len(kriging_coarse_anchors)
        for name in methods:
            if name == K_TARGET and mesh_pair is not None:
                rankers[name] = PairedMeshKriging(benchmark, target_data, mesh_pair)
            elif name in TARGET_METHODS and name not in REGIONAL_METHODS:
                if name in mesh_fields:
                    features = mesh_fields[name][1].features
                else:
                    features = fields[True][1].features if name in (NEURAL_TARGET, NEURAL_SUPPORT, NEURAL_PROMOTION_POOL) else None
                rankers[name] = TargetRanking(benchmark, target_data, features=features,
                                              support_aware=name in SUPPORT_METHODS)
        out["verification_spacing_mm"] = reference_h
        out["verification_training_shapes"] = int(target_data["train_size"])
        out["target_archive_sha256"] = digest(args.target_archive)
        out["verification_residual_expectation"] = "analytic_conditional_normal"
        out["target_rank_fit"] = {name: ranker.records for name, ranker in rankers.items()}
        out["target_rank_fit_seconds"] = perf_counter() - t0
    calibration = {}
    if args.calibrate_promotion:
        started = perf_counter()
        calibration = calibrate_promotion(benchmark, archive, paired, fields[True][0], tasks, methods, training_seed)
        out["promotion_calibration"] = calibration
        out["promotion_calibration_seconds"] = perf_counter() - started
    out["held_out_paired_prediction"] = paired_validation(benchmark, paired, fields, kriging)
    if peak_fields is not None:
        out["held_out_peak_aware_prediction"] = paired_validation(benchmark, paired, {True: peak_fields}, peak_kriging)
    if fine_peak_fields is not None:
        out["held_out_fine_peak_aware_prediction"] = paired_validation(benchmark, paired, {True: fine_peak_fields}, None)
    for method, models in mesh_fields.items():
        out[f"held_out_{method}_prediction"] = paired_validation(benchmark, paired, {True: models}, None)
    reference_cache = {}
    for task in tasks:
        pool = design_pool(benchmark, task, args.seed, 8)
        rows = []
        for name in methods:
            prior = calibration[name][task.name]["prior"] if calibration else None
            if name in (K_GRADIENT, K_PEAK, K_SPAN, K_TARGET, K_SUPPORT, K_PROMOTION_POOL):
                models = peak_kriging if name == K_PEAK else kriging
                row = learned_search(benchmark, task, models, solvers, pool, reference_cache, args.seed, name,
                                     dense_final=args.dense_final_recovery, span_goal=span.get(name),
                                     reserve_coarse_best=args.reserve_coarse_best, promotion_prior=prior,
                                     target_ranking=rankers.get(name), compare_target=target_data is not None,
                                     excluded_geometries=excluded_geometries,
                                     kriging_coarse_anchors=kriging_coarse_anchors if name == K_TARGET else None)
            elif name.startswith("kriging"):
                models, delta = kriging
                row = search(benchmark, task, models, delta, solvers, pool, reference_cache, args.seed, name)
            else:
                models = {NEURAL_PEAK: peak_fields, FINE_PEAK: fine_peak_fields,
                          SPAN_PEAK: fine_peak_fields, **mesh_fields}.get(name)
                if models is None:
                    models = fields[name != NO_RANK]
                row = learned_search(benchmark, task, models, solvers, pool, reference_cache, args.seed,
                                     name, dense_final=args.dense_final_recovery, span_goal=span.get(name),
                                     reserve_coarse_best=args.reserve_coarse_best, promotion_prior=prior,
                                     ensemble=ensemble if name == NEURAL_ENSEMBLE else (),
                                     target_ranking=rankers.get(name), regional_ranking=regional_rankers.get(name),
                                     promotion_lookahead=name in regional_rankers and args.regional_promotion_lookahead,
                                     compare_target=target_data is not None,
                                     excluded_geometries=excluded_geometries)
            rows.append(row)
            print(f"{args.case} {args.seed} {task.name} {name}: "
                  f"F {row['fine_selected_peak_mpa']:.3f}, R {row['delivered']['peak_mpa']:.3f}", flush=True)
        out["tasks"].append({**asdict(task), "methods": rows})
        if target_data is not None:
            out["distinct_verification_solves"] = len(reference_cache)
        save_json(args.output, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(LEVELS), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--training-seed", type=int, help="Override only the neural fits and promotion calibration.")
    parser.add_argument("--method",
                        choices=(*METHODS, ONLINE_TANGENT, RANK_FIXED, RANK_FEEDBACK, RANK_CONTRAST, NEURAL_PEAK, K_PEAK,
                                 FINE_PEAK, *SPAN_METHODS),
                        nargs="+")
    parser.add_argument("--task", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-final-recovery", action="store_true",
                        help="Choose the final shape with an additional dense stress recovery from each fine solution.")
    parser.add_argument("--reserve-coarse-best", action="store_true",
                        help="Use the final fine slot for the best measured coarse shape if it has not received a fine solve.")
    parser.add_argument("--calibrate-promotion", action="store_true",
                        help="Learn fine promotion from the measured coarse and estimated fine orderings.")
    parser.add_argument("--target-archive", type=Path,
                        help="Use matched target-grid labels and an equal shared-start plus finalist verification budget.")
    parser.add_argument("--regional-labels", type=Path,
                        help="Use the physical regions of the exact verification label archive.")
    parser.add_argument("--profile-verification", type=Path,
                        help="Forecast the local extremum from a spatial stress profile on the verification grid.")
    parser.add_argument("--paired-verification", type=Path,
                        help="Value a shape by its least stress improvement from the verified start on two meshes.")
    parser.add_argument("--competitive-verification-reference", action="store_true",
                        help="Measure paired mesh improvements relative to the best feasible archived peak on each mesh.")
    parser.add_argument("--regional-promotion-lookahead", action="store_true",
                        help="Value a new coarse trial by its effect on the next fine promotion.")
    parser.add_argument("--warm-coarse-from-archive", action="store_true",
                        help="Condition the regional optimizer's coarse field on the archived coarse stress fields.")
    parser.add_argument("--warm-kriging-from-archive", action="store_true",
                        help="Give target Kriging the archived coarse fields available to the regional optimizer.")
    parser.add_argument("--exclude-target-archive", type=Path,
                        help="Also exclude these labeled shapes from the comparison candidates without using their stresses.")
    args = parser.parse_args()
    if args.method and len(set(args.method)) != len(args.method):
        parser.error("Choose distinct methods.")
    if args.dense_final_recovery and any(m in ("kriging_greedy", "kriging_lookahead") for m in (args.method or METHODS)):
        parser.error("Choose continuous or neural methods explicitly for dense final recovery.")
    if args.dense_final_recovery and any(m in SPAN_METHODS for m in (args.method or METHODS)):
        parser.error("The interval methods already use interval stress recovery for selection.")
    if args.reserve_coarse_best and any(m not in SPAN_METHODS for m in (args.method or METHODS)):
        parser.error("The reserved fine slot uses the measured interval objective.")
    if args.calibrate_promotion and any(m not in (K_SPAN, NEURAL_SPAN) for m in (args.method or METHODS)):
        parser.error("Promotion calibration requires neural_span or kriging_span.")
    methods = args.method or METHODS
    if args.profile_verification is not None and (REGIONAL_POOL not in methods or args.target_archive is None
                                                      or args.regional_labels is None or args.paired_verification is not None):
        parser.error("Profile verification requires the regional optimizer and the primary verification labels.")
    if args.competitive_verification_reference and args.paired_verification is None:
        parser.error("The competitive verification reference requires --paired-verification.")
    if args.paired_verification is not None and (args.target_archive is None or args.regional_labels is None or
                                                  any(m not in (REGIONAL_POOL, K_TARGET) for m in methods)):
        parser.error("Paired verification requires the regional labels, target archive and regional or target Kriging methods.")
    if args.exclude_target_archive is not None and args.target_archive is None:
        parser.error("--exclude-target-archive requires --target-archive.")
    if args.target_archive is not None and args.case not in TARGET_SPACING:
        parser.error("Target verification supports bracket and hatch_flex.")
    if args.target_archive is not None and (args.calibrate_promotion or
            any(name not in (*TARGET_CONTROLS, *TARGET_METHODS) for name in methods)):
        parser.error("Choose explicit interval controls or target methods for target verification.")
    if args.case != "bracket" and any(m in MESH_METHODS for m in methods):
        parser.error("The mesh-aware stress transfer uses the bracket probe layout.")
    if args.warm_kriging_from_archive and (K_TARGET not in methods or args.regional_labels is None or args.target_archive is None):
        parser.error("Archived Kriging conditioning requires kriging_target, --regional-labels and --target-archive.")
    if args.regional_promotion_lookahead and all(name not in REGIONAL_METHODS for name in methods):
        parser.error("The fine promotion lookahead requires a regional method.")
    if args.warm_coarse_from_archive and all(name not in REGIONAL_METHODS for name in methods):
        parser.error("Use archived coarse conditioning with a regional method.")
    if any(name in REGIONAL_METHODS for name in methods) and args.regional_labels is None:
        parser.error("The regional methods require --regional-labels.")
    if args.target_archive is None and any(name in TARGET_METHODS for name in methods):
        parser.error("The target methods require --target-archive.")
    run(args)


if __name__ == "__main__":
    main()
