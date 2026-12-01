"""Replay budgeted selection policies on a paired deck IGA catalogue."""

from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist

from .deck import LOWER, UPPER, stress_profiles


POLICIES = ("coarse", "scalar_ei", "field_ei", "decision")
TASK_NAMES = ("uniform", "inner_bias", "end_bias", "pressure_envelope")


def responses(modes, pressures):
    peaks = stress_profiles(modes, pressures).max(axis=-1)
    selections = [[0], [1], [len(pressures) - 1], list(range(1, len(pressures)))]
    slot_peaks = [peaks[..., cases].max(axis=-1) for cases in selections]
    return (np.stack([p.max(axis=-1) for p in slot_peaks], axis=-1),
            np.stack([p.argmax(axis=-1) for p in slot_peaks], axis=-1))


class GaussianDiscrepancy:
    """A shared Matérn kernel with empirical correlations between responses."""

    def __init__(self, shapes, observed, count=64):
        values = ((shapes - LOWER) / (UPPER - LOWER)).reshape(len(shapes), -1)
        radius = np.sqrt(5.0) * cdist(values, values) / 0.60
        covariance = (1.0 + radius + radius**2 / 3.0) * np.exp(-radius)
        self.observed = np.asarray(observed, dtype=int)
        self.cross = covariance[:, self.observed]
        training = self.cross[self.observed] + np.eye(len(observed)) * 1.0e-6
        self.factor = cho_factor(training, lower=True)
        post = covariance - self.cross @ cho_solve(self.factor, self.cross.T)
        self.row_factor = np.linalg.cholesky((post + post.T) * 0.5 + np.eye(len(shapes)) * 1e-8)
        self.count = count

    def draws(self, coarse, observed_fine, seed):
        """Use only the revealed fine responses and preserve each draw across loads."""
        residual = observed_fine - coarse[self.observed]
        flat = residual.reshape(len(residual), -1)
        mean = flat.mean(axis=0)
        centred = flat - mean
        posterior_mean = mean + self.cross @ cho_solve(self.factor, centred)
        whitened = solve_triangular(self.factor[0], centred, lower=True)
        whitened /= np.sqrt(max(1, len(residual) - 1))
        rng = np.random.default_rng(seed)
        white = rng.standard_normal((self.count, len(coarse), len(residual)))
        random = (self.row_factor @ white) @ whitened
        draws = (posterior_mean + random).reshape((self.count,) + coarse.shape) + coarse
        draws[:, self.observed] = observed_fine
        return draws


def scores(policy, shapes, coarse, observed, observed_fine, pressures, seed):
    coarse_peak, coarse_slot = responses(coarse, pressures)
    fine_peak, _ = responses(observed_fine, pressures)
    best = fine_peak.min(axis=0)
    spread = np.maximum(1.0, np.ptp(coarse_peak, axis=0))
    if policy == "coarse":
        return ((best - coarse_peak) / spread).mean(axis=1)

    gp = GaussianDiscrepancy(shapes, observed)
    if policy == "scalar_ei":
        samples = gp.draws(coarse_peak, fine_peak, seed)
    else:
        samples, slot = responses(gp.draws(coarse, observed_fine, seed), pressures)
    improvement = np.maximum(0.0, best - samples)
    result = improvement
    if policy == "decision":
        reference = coarse_peak.argmin(axis=0)
        task = np.arange(len(TASK_NAMES))
        reference_score = samples[:, reference, task]
        credible_incumbent = np.minimum(reference_score, best)
        gain = np.maximum(0.0, credible_incumbent[:, None, :] - samples)
        switched = slot != coarse_slot
        reference_switched = switched[:, reference, task]
        # Only credit a root switch when it changes a design's relative value.
        result = improvement + gain * (switched | reference_switched[:, None, :])
    return (result / spread).mean(axis=(0, 2))


def load_pair(coarse_path, fine_path):
    fields = ("shape_mm", "pressure_cases", "stress_modes_mpa", "stations_mm")
    with np.load(coarse_path, allow_pickle=False) as low, np.load(fine_path, allow_pickle=False) as high:
        for key in fields:
            if key not in low or key not in high or not (np.isfinite(low[key]).all() and np.isfinite(high[key]).all()):
                raise ValueError(f"Both archives must contain finite {key}.")
        shapes = low["shape_mm"]
        geometry_ids = low["geometry_id"] if "geometry_id" in low else np.arange(len(shapes))
        fine_ids = high["geometry_id"] if "geometry_id" in high else np.arange(len(shapes))
        pressures = low["pressure_cases"]
        coarse = low["stress_modes_mpa"]
        fine = high["stress_modes_mpa"]
        if (shapes.ndim != 3 or shapes.shape[-1] != 3 or coarse.ndim != 5
                or coarse.shape != fine.shape or coarse.shape[0] != len(shapes)
                or coarse.shape[-2] != 3 or pressures.ndim != 2
                or geometry_ids.shape != (len(shapes),)
                or not np.issubdtype(geometry_ids.dtype, np.integer)
                or len(np.unique(geometry_ids)) != len(shapes)
                or not np.array_equal(geometry_ids, fine_ids)
                or low["stations_mm"].shape != coarse.shape[:3] + (2,)
                or len(pressures) < 4 or pressures.shape[-1] != coarse.shape[-1]
                or not np.array_equal(shapes, high["shape_mm"])
                or not np.array_equal(pressures, high["pressure_cases"])
                or not np.array_equal(low["stations_mm"], high["stations_mm"])):
            raise ValueError("Geometry, pressure or stress station correspondence differs.")
    return geometry_ids, shapes, pressures, coarse, fine


def run_replay(coarse_path, fine_path, budget, seeds):
    geometry_ids, shapes, pressures, coarse, fine = load_pair(coarse_path, fine_path)
    if not 4 < budget <= len(shapes):
        raise ValueError("Budget must allow four initial and at least one further fine observation.")
    fine_peak, finest_sites = responses(fine, pressures)
    exact_catalogue_best = fine_peak.min(axis=0)
    runs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        initial = [0, *sorted(map(int, rng.choice(np.arange(1, len(shapes)), 3, replace=False)))]
        for policy in POLICIES:
            observed = initial.copy()
            trajectory = [dict(fine_evaluations=len(observed), selected_geometry=None,
                               incumbent_mpa=fine_peak[observed].min(axis=0).tolist())]
            start = perf_counter()
            while len(observed) < budget:
                acquisition = scores(policy, shapes, coarse, observed, fine[observed], pressures,
                                     seed + 1009 * len(observed))
                acquisition[observed] = -np.inf
                next_point = int(np.argmax(acquisition))
                observed.append(next_point)
                trajectory.append(dict(fine_evaluations=len(observed), selected_geometry=int(geometry_ids[next_point]),
                                       incumbent_mpa=fine_peak[observed].min(axis=0).tolist()))
            selected = np.asarray(observed)[fine_peak[observed].argmin(axis=0)]
            incumbent = fine_peak[selected, np.arange(len(TASK_NAMES))]
            runs.append(dict(seed=seed, policy=policy, observed_geometry=geometry_ids[observed].tolist(),
                             selected_geometry=geometry_ids[selected].tolist(),
                             selected_slot_index=finest_sites[selected, np.arange(len(TASK_NAMES))].tolist(),
                             terminal_regret_mpa=(incumbent - exact_catalogue_best).tolist(),
                             controller_seconds=perf_counter() - start, trajectory=trajectory))
    return dict(schema="iga.shape.discrete_replay.v1", scope="Retrospective paired IGA catalogue",
                tasks=list(TASK_NAMES), policies=list(POLICIES), initial_count=4,
                fine_budget=budget, fine_catalogue_best_mpa=exact_catalogue_best.tolist(), runs=runs)
