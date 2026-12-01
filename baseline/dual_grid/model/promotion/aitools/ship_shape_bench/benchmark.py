"""Shared constraints, loads and refinement levels for the two case families."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import brentq

from ..iga_hatch_opt import geometry as hatch
from ..iga_hatch_opt import flexible_geometry as flexible
from ..iga_hatch_opt.__main__ import TASKS as HATCH_TASKS
from ..iga_hatch_opt.bm1 import BM1
from . import bracket_geometry as bracket
from .bracket_iga import BracketIGA, von_mises


@dataclass(frozen=True)
class DesignTask:
    name: str
    loads: tuple
    limit: float


BRACKET_TASKS = tuple(
    DesignTask(f"{name}_mass_{bound:g}", tuple(product(hydro, equipment)), bound)
    for name, hydro, equipment in (("light", (0.65, 0.95), (0.65, 0.95)),
                                   ("nominal", (0.85, 1.00), (0.80, 1.00)),
                                   ("high", (1.00, 1.30), (1.00, 1.25)))
    for bound in (0.95, 1.05)
)


class Benchmark:
    def __init__(self, name, archive):
        self.name = name
        self.is_bracket = name == "bracket"
        if self.is_bracket:
            self.dimension = 4
            self.nominal = bracket.normalized(bracket.NOMINAL)
            self.nominal_mass = bracket.bracket_mass(bracket.NOMINAL)
            self.geometry = bracket.geometry_record
            self.tasks = BRACKET_TASKS
            self.online_spacing, self.check_spacing = 52., 26.
            self.online = BracketIGA(self.online_spacing, int(archive["probe_count"]))
            self.check = BracketIGA(self.check_spacing, 81)
        elif name in ("hatch", "hatch_flex"):
            from ..iga_hatch_opt.search import geometry_record

            model_geometry = flexible if name == "hatch_flex" else hatch
            self.nominal = model_geometry.normalized(model_geometry.NOMINAL)
            self.dimension = len(self.nominal)
            self.geometry = flexible.geometry_record if name == "hatch_flex" else geometry_record
            self.tasks = tuple(DesignTask(t.name, ((1., t.lower_load), (1., t.upper_load)), t.minimum_opening)
                               for t in HATCH_TASKS)
            self.online_spacing, self.check_spacing = 48., 20.
            probes = int(archive["corner_count"]), int(archive["straight_count"])
            self.online = BM1(self.online_spacing, *probes, geometry=model_geometry)
            self.check = BM1(self.check_spacing, 401, 121, geometry=model_geometry)
        else:
            raise ValueError(f"Unknown benchmark {name}.")

    @lru_cache(maxsize=100000)
    def geometry_ratio(self, x):
        if self.is_bracket:
            return bracket.bracket_mass(bracket.physical(x)) / self.nominal_mass
        if self.name == "hatch_flex":
            return float(flexible.area_ratio(x))
        return float(hatch.area_ratio(x))

    @lru_cache(maxsize=100000)
    def curve_margin(self, x):
        return flexible.convexity_margin(x) if self.name == "hatch_flex" else float("inf")

    def margin(self, x, task):
        ratio = self.geometry_ratio(tuple(x))
        return task.limit - ratio if self.is_bracket else min(ratio - task.limit, self.curve_margin(tuple(x)))

    def feasible_start(self, task):
        if self.margin(self.nominal, task) >= 0.:
            return self.nominal.copy()
        dimension = 3 if self.name == "hatch_flex" else self.dimension
        corners = np.asarray(list(product((-1., 1.), repeat=dimension)))
        corners = np.pad(corners, ((0, 0), (0, self.dimension - dimension)))
        best = max(corners, key=lambda x: self.margin(x, task))
        if self.margin(best, task) < 0.:
            raise ValueError(f"No feasible starting geometry for {task.name}.")
        change = best - self.nominal
        t = brentq(lambda alpha: self.margin(self.nominal + alpha * change, task), 0., 1.)
        return self.nominal + min(1., t + 1.0e-9) * change

    def combine_loss(self, combined):
        if self.is_bracket:
            combined = von_mises(combined.reshape(*combined.shape[:-1], -1, 3))
        else:
            combined = np.abs(combined)
        return combined.max(axis=(-2, -1))

    def objective(self, stress, task):
        return self.combine_loss(np.asarray(task.loads) @ stress)

    def evaluate(self, x, task, fine=False):
        model = self.check if fine else self.online
        response = model.evaluate(x)
        equilibrium = response.reaction_error if self.is_bracket else response.force_error
        if not np.isfinite(response.stress).all() or response.residual > 1.0e-8 or equilibrium > 3.0e-6:
            raise ArithmeticError(f"IGA geometry did not meet force balance in {self.name}, {task.name}.")
        return response, float(self.objective(response.stress, task)), equilibrium
