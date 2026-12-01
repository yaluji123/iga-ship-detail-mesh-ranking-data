"""Run the matched search with all new contours restricted to fixed CAD mass."""

from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from . import bracket_geometry
from .benchmark import Benchmark
from .equal_mass_domain import EqualMassBracketDomain
from .neural_shape import learned_search


SHARED_START_UNIT = (.51, .52, .49)
GLOBAL_POOL_EXPONENT = 8


class EqualMassBenchmark(Benchmark):
    """Keep four CAD coordinates for the stress model and enforce equal mass online."""

    def __init__(self, name, archive):
        if name != "bracket":
            raise ValueError("The fixed-mass design domain is defined for the side bracket.")
        super().__init__(name, archive)
        self.domain = EqualMassBracketDomain()
        self.geometry = self._geometry_record

    def _check_task(self, task):
        if abs(task.limit * self.nominal_mass - self.domain.target_mass_kg) > self.domain.mass_tolerance_kg:
            raise ValueError("The equal-mass search must use the task at 95% of nominal added mass.")

    def feasible_start(self, task):
        self._check_task(task)
        return self.domain.shape(SHARED_START_UNIT)

    def margin(self, x, task):
        self._check_task(task)
        point = np.asarray(x, dtype=float)
        if point.shape != (self.dimension,) or not np.isfinite(point).all() or np.any(np.abs(point) > 1. + 1.e-12):
            return -np.inf
        error = abs(self.geometry_ratio(tuple(point)) * self.nominal_mass - self.domain.target_mass_kg)
        slack = self.domain.mass_tolerance_kg - error
        return slack / self.nominal_mass if slack >= 0. else -np.inf

    def mass_coordinates(self, x):
        coordinates = self.domain.inverse(x)
        mass = self.geometry_ratio(tuple(x)) * self.nominal_mass
        return {
            "equal_mass_unit_coordinates": coordinates.tolist(),
            "added_bracket_mass_kg": mass,
            "added_mass_error_kg": mass - self.domain.target_mass_kg,
        }

    def _geometry_record(self, x):
        shape = bracket_geometry.geometry_record(x)
        shape.update(self.mass_coordinates(x))
        return shape


def _map_unique(domain, unit_points):
    return np.stack([domain.shape(u) for u in dict.fromkeys(map(tuple, unit_points))])


def design_pool(benchmark, task, seed, exponent=GLOBAL_POOL_EXPONENT):
    """Sample the chart interior, faces and boundary intersections."""
    benchmark.feasible_start(task)
    domain = benchmark.domain
    frame = qmc.Sobol(domain.dimension, scramble=True, seed=seed)
    bulk = frame.random_base2(exponent)
    faces = bulk[::3].copy()
    order = np.arange(len(faces))
    dimensions = (order // 2) % domain.dimension
    faces[order, dimensions] = order % 2
    grid = np.array(list(product((0., .5, 1.), repeat=domain.dimension)))
    return _map_unique(domain, np.vstack((bulk, faces, grid)))


def next_equal_mass_vertex(benchmark, task, global_pool, visited, center, radius, seed, round_id):
    domain = benchmark.domain
    frame = qmc.Sobol(domain.dimension, scramble=True, seed=seed + 1009 * round_id)
    perturbation = 2. * frame.random_base2(6) - 1.
    axes = np.eye(domain.dimension)
    offsets = np.vstack((perturbation, .25 * perturbation, axes, -axes))
    center = domain.inverse(center)
    unit = np.clip(center + .5 * radius * offsets, 0., 1.)
    local = _map_unique(domain, unit)
    known = {tuple(np.round(x, 10)) for x in visited}
    candidates = []
    for shape in np.vstack((global_pool, local)):
        key = tuple(np.round(shape, 10))
        if key not in known:
            candidates.append(shape)
            known.add(key)
    if not candidates:
        raise ArithmeticError(f"No new fixed-mass contour remains in {task.name}.")
    return np.stack(candidates)


def refine_equal_mass(benchmark, task, acquisition, anchors, visited, radius):
    domain = benchmark.domain
    proposals, iterations = [], 0
    compared = np.vstack((visited, anchors)) if len(visited) else np.asarray(anchors)
    extent = .5 * min(radius, .24)

    def loss(u):
        x = domain.shape(u)
        value, grad_x = acquisition.value_and_gradient(x)
        return value, domain.jacobian(u).T @ grad_x

    for shape in anchors:
        u = domain.inverse(shape)
        lower, upper = np.maximum(u - extent, 0.), np.minimum(u + extent, 1.)
        bounds = list(zip(lower, upper, strict=True))
        result = minimize(loss, u, jac=True, method="SLSQP", bounds=bounds,
                          options={"maxiter": 22, "ftol": 2.e-5})
        iterations += result.nit
        if not np.isfinite(result.x).all():
            continue
        x = domain.shape(np.clip(result.x, lower, upper))
        if benchmark.margin(x, task) < 0.:
            raise ArithmeticError("Refinement returned a contour outside the fixed-mass tolerance.")
        if np.min(np.max(np.abs(compared - x), axis=1)) > 1.e-4:
            proposals.append(x)
            compared = np.vstack((compared, x))
    return proposals, iterations


def search_equal_mass(benchmark, task, fields, solvers, pool, reference_cache, seed, name, **kwargs):
    """Use the same measured-search loop with mapped proposals and a strict mass check."""
    if not isinstance(benchmark, EqualMassBenchmark):
        raise TypeError("Pass the equal-mass benchmark to the fixed-mass search.")
    pool = np.asarray(pool, dtype=float)
    if pool.size == 0:
        pool = design_pool(benchmark, task, seed)
    elif pool.ndim != 2 or pool.shape[1] != benchmark.dimension or any(
            benchmark.margin(x, task) < 0. for x in pool):
        raise ValueError("The global pool must contain feasible four-coordinate fixed-mass contours.")
    row = learned_search(benchmark, task, fields, solvers, pool, reference_cache, seed, name,
                         next_candidates=next_equal_mass_vertex, refine=refine_equal_mass, **kwargs)
    for event in row["events"]:
        event.update(benchmark.mass_coordinates(event["normalized"]))
    row["equal_mass_domain"] = {
        "target_mass_kg": benchmark.domain.target_mass_kg,
        "mass_tolerance_kg": benchmark.domain.mass_tolerance_kg,
        "search_dimension": benchmark.domain.dimension,
        "cad_dimension": benchmark.dimension,
        "shared_start_unit_coordinates": list(SHARED_START_UNIT),
    }
    return row
