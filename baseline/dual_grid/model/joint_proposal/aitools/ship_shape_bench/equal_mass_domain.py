"""Three unit-box coordinates for a bracket of fixed added CAD mass."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import bracket_geometry as geometry


TARGET_MASS_KG = 25.558340471787346
MASS_TOL_KG = 1.e-8
_ROOT_ENDPOINT_TOL_KG = 1.e-12
_BRANCH_TOL_KG = 1.e-9
_BOX_TOL = 1.e-12
_CAD_WIDTH = geometry.BOUNDS[:, 1] - geometry.BOUNDS[:, 0]


class DomainKinkError(ValueError):
    """An active mass endpoint has switched which fillet bounds it."""


@lru_cache(maxsize=4_096)
def _mass(setback, weight, side):
    return geometry.fillet_mass(geometry.make_fillet(setback, weight, bool(side)))


def _coordinates(values, size, lower, upper):
    v = np.asarray(values, dtype=float)
    if (v.shape != (size,) or not np.isfinite(v).all() or
            np.any(v < lower - _BOX_TOL) or np.any(v > upper + _BOX_TOL)):
        raise ValueError(f"Expected {size} finite coordinates in [{lower:g}, {upper:g}].")
    return tuple(np.clip(v, lower, upper))


@dataclass(frozen=True)
class _Interval:
    low_terms: tuple[float, float]
    high_terms: tuple[float, float]
    weights: tuple[float, float]

    @property
    def low(self):
        return max(self.low_terms)

    @property
    def high(self):
        return min(self.high_terms)


@lru_cache(maxsize=2_048)
def _allocation(weights):
    lower_min, lower_max = (_mass(s, weights[0], 0) for s in geometry.BOUNDS[0])
    upper_min, upper_max = (_mass(s, weights[1], 1) for s in geometry.BOUNDS[1])
    interval = _Interval((lower_min, TARGET_MASS_KG - upper_max),
                         (lower_max, TARGET_MASS_KG - upper_min), weights)
    if interval.high - interval.low <= _ROOT_ENDPOINT_TOL_KG:
        raise ValueError("The two weight ratios leave no nondegenerate fixed-mass allocation.")
    return interval


def _solve_setback(wanted_mass, weight, side):
    lo, hi = geometry.BOUNDS[side]

    def difference(setback):
        return _mass(setback, weight, side) - wanted_mass

    a, b = difference(lo), difference(hi)
    if abs(a) <= _ROOT_ENDPOINT_TOL_KG:
        return float(lo)
    if abs(b) <= _ROOT_ENDPOINT_TOL_KG:
        return float(hi)
    if not a < 0. < b:
        raise ValueError("The requested component mass is outside the setback interval.")
    return brentq(difference, lo, hi, xtol=1.e-9)


@lru_cache(maxsize=2_048)
def _shape_state(unit):
    weights = tuple(geometry.BOUNDS[2:, 0] + np.asarray(unit[1:]) * _CAD_WIDTH[2:])
    interval = _allocation(weights)
    assigned_lower = interval.low + unit[0] * (interval.high - interval.low)
    wanted = assigned_lower, TARGET_MASS_KG - assigned_lower
    setbacks = tuple(_solve_setback(wanted[i], weights[i], i) for i in range(2))
    physical = setbacks + weights
    achieved = sum(_mass(setbacks[i], weights[i], i) for i in range(2))
    if abs(achieved - TARGET_MASS_KG) > MASS_TOL_KG:
        raise ArithmeticError("The resulting CAD parameters failed the fixed-mass tolerance.")
    return physical, interval


def _mass_weight_slope(setback, weight, side):
    step = 2.e-5
    return (_mass(setback, weight + step, side) - _mass(setback, weight - step, side)) / (2. * step)


def _mass_setback_slope(setback, weight, side):
    step = .01
    return (_mass(setback + step, weight, side) - _mass(setback - step, weight, side)) / (2. * step)


def _endpoint_tangent(interval, lower, factor, weight_tangent):
    if factor == 0.:
        return np.zeros(3)
    terms = interval.low_terms if lower else interval.high_terms
    if abs(terms[0] - terms[1]) <= _BRANCH_TOL_KG:
        raise DomainKinkError("Use feasible one-sided directions at the mass-allocation branch switch.")
    side = int(terms[1] > terms[0]) if lower else int(terms[1] < terms[0])
    end = int(not lower) if side == 0 else int(lower)
    derivative = _mass_weight_slope(geometry.BOUNDS[side, end], interval.weights[side], side)
    sign = 1. if side == 0 else -1.
    return factor * sign * derivative * weight_tangent[side]


class EqualMassBracketDomain:
    """Map (mass split, lower weight, upper weight) to normalized CAD shape."""

    dimension = 3
    target_mass_kg = TARGET_MASS_KG
    mass_tolerance_kg = MASS_TOL_KG

    def shape(self, unit):
        """Return four normalized CAD coordinates in [-1, 1]."""
        u = _coordinates(unit, self.dimension, 0., 1.)
        physical, _ = _shape_state(u)
        return geometry.normalized(physical)

    def inverse(self, shape):
        """Recover unit coordinates from a feasible normalized fixed-mass shape."""
        normal = _coordinates(shape, 4, -1., 1.)
        physical = geometry.physical(normal)
        setbacks, weights = physical[:2], tuple(physical[2:])
        masses = [_mass(setbacks[i], weights[i], i) for i in range(2)]
        if abs(sum(masses) - TARGET_MASS_KG) > MASS_TOL_KG:
            raise ValueError("The CAD shape does not have the prescribed added mass.")
        interval = _allocation(weights)
        split = (masses[0] - interval.low) / (interval.high - interval.low)
        precision = MASS_TOL_KG / (interval.high - interval.low)
        if not -precision <= split <= 1. + precision:
            raise ValueError("The lower fillet mass lies outside the feasible split interval.")
        weight_units = (physical[2:] - geometry.BOUNDS[2:, 0]) / _CAD_WIDTH[2:]
        return np.r_[np.clip(split, 0., 1.), np.clip(weight_units, 0., 1.)]

    def jacobian(self, unit):
        """Return dx/du, with implicit setback derivatives for the active allocation."""
        u = _coordinates(unit, self.dimension, 0., 1.)
        physical, interval = _shape_state(u)
        weight_tangent = np.eye(3)[1:, :] * _CAD_WIDTH[2:, None]
        lower_tangent = (_endpoint_tangent(interval, True, 1. - u[0], weight_tangent) +
                         _endpoint_tangent(interval, False, u[0], weight_tangent))
        lower_tangent[0] = interval.high - interval.low
        setback_rows = []
        for side, assignment_tangent in enumerate((lower_tangent, -lower_tangent)):
            weight, setback = physical[2 + side], physical[side]
            mass_s = _mass_setback_slope(setback, weight, side)
            if mass_s <= 0.:
                raise ArithmeticError("Expected a positive added-mass derivative with respect to setback.")
            mass_w = _mass_weight_slope(setback, weight, side)
            setback_rows.append((assignment_tangent - mass_w * weight_tangent[side]) / mass_s)
        physical_tangent = np.vstack((setback_rows, weight_tangent))
        return physical_tangent * (2. / _CAD_WIDTH[:, None])
