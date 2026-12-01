"""Matched-budget IGA and neural-assisted searches on BM-1."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize
from scipy.special import logsumexp

from .bm1 import Response
from .geometry import NOMINAL, OPEN_X, OPEN_Y, area_jacobian, area_ratio, normalized, opening_area, physical


TEMPERATURE = 0.75
AREA_TOLERANCE = 1.0e-8


@dataclass(frozen=True)
class Task:
    name: str
    lower_load: float
    upper_load: float
    minimum_opening: float

    def __post_init__(self):
        if (not np.isfinite([self.lower_load, self.upper_load, self.minimum_opening]).all()
                or self.lower_load > self.upper_load or self.minimum_opening <= 0.):
            raise ValueError("Set a finite ordered load interval and a positive minimum opening ratio.")

    def margin(self, x):
        return 100.0 * (area_ratio(x) - self.minimum_opening)

    def margin_jacobian(self, x):
        return 100.0 * area_jacobian(x)


def loss(stress, task, jacobian=None):
    """Envelope of the absolute axial stress over probes and the load interval."""
    loads = np.array([[1., task.lower_load], [1., task.upper_load]])
    field = (loads @ stress).ravel()
    signed = np.r_[field, -field]
    levels = signed / TEMPERATURE
    normalizer = logsumexp(levels)
    peak = float(np.max(signed))
    objective = float(TEMPERATURE * normalizer)
    if jacobian is None:
        return peak, objective, None
    slopes = np.einsum("lm,mpd->lpd", loads, jacobian).reshape(-1, 3)
    gradients = np.exp(levels - normalizer)
    return peak, objective, (gradients[:len(field)] - gradients[len(field):]) @ slopes


def start_for(task, start):
    start = np.asarray(start, dtype=float)
    if start.shape != (3,) or not np.isfinite(start).all() or np.any(np.abs(start) > 1.0):
        raise ValueError("The start is outside the normalized CAD box.")
    if task.margin(start) >= -100.0 * AREA_TOLERANCE:
        return start.copy()
    wide_opening = np.array([-1.0, -1.0, 1.0])
    if task.margin(wide_opening) < 0.:
        raise ValueError("This minimum opening is outside the geometry family.")
    low, high = 0., 1.
    for _ in range(44):
        blend = (low + high) * 0.5
        point = start + blend * (wide_opening - start)
        if task.margin(point) >= 0.:
            high = blend
        else:
            low = blend
    return start + high * (wide_opening - start)


def geometry_record(x):
    rx, ry, w = physical(x)
    return {"normalized": x.tolist(), "parameters": [float(rx), float(ry), float(w)],
            "quarter_opening_mm2": float(opening_area((rx, ry, w))),
            "opening_ratio": float(area_ratio(x)),
            "nurbs": {"degree": 2, "knots": [0., 0., 0., 1., 1., 1.],
                      "control_points_mm": [[OPEN_X - rx, OPEN_Y], [OPEN_X, OPEN_Y], [OPEN_X, OPEN_Y - ry]],
                      "weights": [1., float(w), 1.]}}


@dataclass
class Evaluation:
    x: np.ndarray
    response: Response
    feasible: bool
    peak: float
    objective: float
    gradient: np.ndarray | None

    def record(self):
        return {"geometry": geometry_record(self.x), "feasible": bool(self.feasible),
                "peak_mpa": self.peak, "smoothed_peak_mpa": self.objective,
                "equilibrium_residual": self.response.residual,
                "axial_force_error": self.response.force_error, "seconds": self.response.seconds}


class BudgetExhausted(RuntimeError):
    pass


class Oracle:
    def __init__(self, solver, task, budget, sensitivities=False):
        if budget < 1:
            raise ValueError("The IGA budget includes at least the starting evaluation.")
        self.solver = solver
        self.task = task
        self.budget = budget
        self.sensitivities = sensitivities
        self.events = []
        self.evaluations = {}
        self.incumbent = None

    def evaluate(self, x):
        x = np.clip(np.asarray(x, dtype=float), -1., 1.)
        key = tuple(x)
        if key in self.evaluations:
            return self.evaluations[key]
        if len(self.events) == self.budget:
            raise BudgetExhausted
        response = self.solver.evaluate(x, sensitivities=self.sensitivities)
        if response.residual > 1.0e-8 or response.force_error > 1.0e-8:
            raise ArithmeticError("IGA trial did not satisfy the equilibrium check.")
        values = loss(response.stress, self.task, response.jacobian)
        result = Evaluation(x, response, self.task.margin(x) >= -100.0 * AREA_TOLERANCE, *values)
        self.evaluations[key] = result
        if result.feasible and (self.incumbent is None or result.peak < self.incumbent.peak):
            self.incumbent = result
        self.events.append({**result.record(), "best_peak_mpa": self.incumbent.peak if self.incumbent else None})
        return result


def secant_correction(current, archive, model, model_at_current, radius):
    entries = [entry for entry in archive.values() if np.linalg.norm(entry.x - current.x) > 0.003][-8:]
    shape = (3, *model_at_current.shape)
    if not entries:
        return np.zeros(shape), 0
    x = np.stack([entry.x for entry in entries])
    delta = x - current.x
    distance = np.linalg.norm(delta, axis=1)
    weight = np.exp(-0.5 * distance / radius) / distance
    errors = np.stack([entry.response.stress for entry in entries]) - model.prediction(x)
    residual_change = errors - (current.response.stress - model_at_current)
    design = delta * weight[:, None]
    observations = residual_change.reshape(len(x), -1) * weight[:, None]
    slope = np.linalg.solve(design.T @ design + 0.05 * np.eye(3), design.T @ observations)
    return slope.reshape(shape), len(entries)


def solve_neural(oracle, start, model, *, anchored=True, use_secants=False):
    current = oracle.evaluate(start)
    radius = 0.65
    attempts = []
    constraint = {"type": "ineq", "fun": oracle.task.margin, "jac": oracle.task.margin_jacobian}
    reason = "budget_exhausted"
    while len(oracle.events) < oracle.budget and radius >= 0.02:
        anchor = model.prediction(current.x)
        correction = current.response.stress - anchor if anchored else 0.
        slope, secants = (secant_correction(current, oracle.evaluations, model, anchor, radius)
                          if use_secants else (np.zeros((3, *anchor.shape)), 0))

        def change(x):
            return np.einsum("d,dmp->mp", x - current.x, slope)

        def predicted(x):
            field, tangent = model.prediction_jacobian(x)
            _, objective, jac = loss(field + correction + change(x), oracle.task, tangent + np.moveaxis(slope, 0, -1))
            return objective / 100., jac / 100.

        lower = np.maximum(-1., current.x - radius)
        upper = np.minimum(1., current.x + radius)
        result = minimize(predicted, current.x, jac=True, method="SLSQP", bounds=Bounds(lower, upper),
                          constraints=constraint, options={"maxiter": 40, "ftol": 1.0e-10})
        trial = result.x
        if np.max(np.abs(trial - current.x)) <= 1.0e-5:
            reason = "surrogate_stationary"
            break
        if oracle.task.margin(trial) < -100.0 * AREA_TOLERANCE:
            attempts.append({"radius": radius, "accepted": False, "reason": "aperture_constraint"})
            radius *= 0.5
            continue
        expected = loss(anchor + correction, oracle.task)[1] - loss(
            model.prediction(trial) + correction + change(trial), oracle.task)[1]
        if not np.isfinite(expected) or expected < 1.0e-5:
            reason = "no_predicted_gain"
            break
        evaluated = oracle.evaluate(trial)
        realized = current.objective - evaluated.objective
        quality = realized / expected
        accepted = (evaluated.feasible and quality >= 0.10
                    and evaluated.peak <= current.peak + 1.0e-10)
        attempts.append({"radius": radius, "accepted": bool(accepted), "expected_mpa": expected,
                         "realized_mpa": realized, "quality": quality, "online_iga_calls": len(oracle.events),
                         "secant_observations": secants})
        if accepted:
            current = evaluated
            if quality >= 0.75:
                radius = min(2., 1.5 * radius)
        else:
            radius *= 0.5
    if radius < 0.02:
        reason = "trust_region_floor"
    return current, reason, attempts


def solve_direct(oracle, start, *, use_gradients):
    oracle.evaluate(start)
    bounds = Bounds(-np.ones(3), np.ones(3))

    def objective(x):
        evaluated = oracle.evaluate(x)
        return (evaluated.objective / 100., evaluated.gradient / 100.) if use_gradients else evaluated.objective / 100.

    reason = "budget_exhausted"
    try:
        if use_gradients:
            constraint = {"type": "ineq", "fun": oracle.task.margin, "jac": oracle.task.margin_jacobian}
            result = minimize(objective, start, jac=True, method="SLSQP", bounds=bounds, constraints=constraint,
                              options={"ftol": 1.0e-10, "maxiter": 5 * oracle.budget})
        else:
            from cobyqa import minimize as minimize_cobyqa

            constraint = NonlinearConstraint(oracle.task.margin, 0., np.inf)
            result = minimize_cobyqa(objective, start, bounds=bounds, constraints=constraint,
                                    options={"maxfev": oracle.budget, "radius_init": 0.35, "radius_final": 0.001,
                                             "feasibility_tol": 1.0e-8})
        reason = str(result.message)
    except BudgetExhausted:
        pass
    return oracle.incumbent, reason, []


def perform_search(solver, task, budget, method, *, model=None, start=None):
    started = perf_counter()
    start = start_for(task, normalized(NOMINAL) if start is None else start)
    oracle = Oracle(solver, task, budget, sensitivities=method == "iga_sqp")
    if method in {"neural_value", "neural_derivative", "neural_goal", "neural_secant", "unanchored_derivative", "kriging"}:
        if model is None:
            raise ValueError("Load a fitted stress model for surrogate search.")
        final, reason, attempts = solve_neural(oracle, start, model, anchored=method != "unanchored_derivative",
                                               use_secants=method == "neural_secant")
    elif method in {"iga_sqp", "iga_cobyqa"}:
        final, reason, attempts = solve_direct(oracle, start, use_gradients=method == "iga_sqp")
    else:
        raise ValueError(f"Unknown search method {method}.")
    return {"method": method, "initial": oracle.events[0], "returned": final.record(), "trials": attempts,
            "events": oracle.events, "online_calls": len(oracle.events), "stop": reason,
            "wall_seconds": perf_counter() - started,
            "iga_seconds": sum(event["seconds"] for event in oracle.events)}


def fine_check(result, task, solver, cache):
    points = [result[key]["geometry"]["normalized"] for key in ("initial", "returned")]
    checks = []
    for point in points:
        key = tuple(point)
        if key not in cache:
            cache[key] = solver.evaluate(point)
        response = cache[key]
        peak, objective, _ = loss(response.stress, task)
        equilibrated = response.residual <= 1.0e-8 and response.force_error <= 1.0e-8
        checks.append(Evaluation(np.asarray(point), response, equilibrated and task.margin(point) >= -100.0 * AREA_TOLERANCE,
                                 peak, objective, None).record())
    initial, candidate = checks
    if not initial["feasible"]:
        raise ArithmeticError("The common starting geometry did not pass fine IGA verification.")
    accepted = candidate["feasible"] and candidate["peak_mpa"] <= initial["peak_mpa"] + 1.0e-10
    return {"initial": initial, "candidate": candidate, "candidate_accepted": accepted,
            "delivered": candidate if accepted else initial, "unique_geometries": len(set(map(tuple, points)))}
