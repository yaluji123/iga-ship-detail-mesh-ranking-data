"""Section and exact rational fillets for the documented bracket reconstruction."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq


HEIGHT = 3200.
LENGTH = 3430.
LOWER_LEVEL = 180.
UPPER_LEVEL = HEIGHT - 180.
WEB_WIDTH = 220.
BOTTOM_ELEVATION = 5500.
DRAFT = 8650.
BRACKET_THICKNESS = 10.
BRACKET_FLANGE_AREA = 100. * BRACKET_THICKNESS
SIDE_THICKNESS = 7.
PLATFORM_THICKNESS = 8.
OUTER_SHELL_THICKNESS = 12.
TRIBUTARY_WIDTH = 600.
INNER_FLANGE_AREA = 700.
PLATFORM_FLANGE_AREA = PLATFORM_THICKNESS * TRIBUTARY_WIDTH
EQUIPMENT_PRESSURE = 0.05
EQUIPMENT_FORCE = 6250. * 9.81
# Fig. 9 places the first T stiffener approximately 1,730 mm from the side at the platform.
EQUIPMENT_LOADED_LENGTH = 1730.
EQUIPMENT_LINE_WIDTH = EQUIPMENT_FORCE / (EQUIPMENT_PRESSURE * EQUIPMENT_LOADED_LENGTH)
DENSITY_KG_MM3 = 7.85e-6
BOUNDS = np.array([[500., 800.], [500., 1000.], [0.80, 1.20], [0.80, 1.20]])
NOMINAL = np.array([600., 600., 1., 1.])

# Trace of the centre of the 12 mm outer plate in Fig. 9 of the older IGA-RB proposal.
# Pixel y=36/512 represents 8,700/5,500 mm. The rendered source preserves aspect ratio.
OUTER_TRACE = np.array([[50, 138], [75, 143], [100, 148], [125, 153], [150, 158.5], [175, 164],
                        [200, 169], [225, 175], [250, 181], [275, 187], [300, 193], [325, 199.5],
                        [350, 206], [375, 212.5], [400, 220], [425, 227.5], [450, 235], [475, 243],
                        [500, 252], [510, 255.5]])
_TRACE_T = (512. - OUTER_TRACE[:, 0]) / 476.
_SCALE = HEIGHT / 476.
_QUADRATIC = np.polynomial.polynomial.polyfit(_TRACE_T, OUTER_TRACE[:, 1] * _SCALE, 2)
_QUADRATIC[0] -= _QUADRATIC.sum()
_AREA_Q, _AREA_W = leggauss(24)


def physical(normal):
    return BOUNDS[:, 0] + (np.asarray(normal) + 1.) * 0.5 * np.diff(BOUNDS, axis=1).ravel()


def normalized(parameters):
    return 2. * (np.asarray(parameters) - BOUNDS[:, 0]) / np.diff(BOUNDS, axis=1).ravel() - 1.


def outer(y):
    return np.polynomial.polynomial.polyval(np.asarray(y) / HEIGHT, _QUADRATIC)


def side_slope(y):
    return (_QUADRATIC[1] + 2. * _QUADRATIC[2] * np.asarray(y) / HEIGHT) / HEIGHT


def inner(y):
    return outer(y) + WEB_WIDTH


def side_crossings(levels, offset):
    result = []
    for level in levels:
        coefficients = _QUADRATIC.copy()
        coefficients[0] += offset - level
        result.extend(HEIGHT * t for t in roots_in_segment(coefficients))
    return np.asarray(result)


def hydrostatic(y):
    return 1025. * 9.81e-9 * np.maximum(0., DRAFT - BOTTOM_ELEVATION - np.asarray(y))


def bezier(control, weight, t):
    t = np.asarray(t)
    first = 1. - t
    b = np.stack((first**2, 2. * weight * first * t, t**2), axis=-1)
    db = np.stack((-2. * first, 2. * weight * (1. - 2. * t), 2. * t), axis=-1)
    w, dw = b.sum(axis=-1)[..., None], db.sum(axis=-1)[..., None]
    point = (b @ control) / w
    return point, (db @ control - dw * point) / w


def roots_in_segment(coefficients):
    """Return open-unit real roots of a quadratic with ascending coefficients."""
    roots = np.polynomial.polynomial.polyroots(coefficients)
    return [float(root.real) for root in roots if abs(root.imag) < 1.0e-11 and 0. < root.real < 1.]


def crossing(control, weight, value, coordinate):
    a, b, c = (control[:, coordinate] - value) * np.array([1., weight, 1.])
    return roots_in_segment((a, 2. * (b - a), a - 2. * b + c))


@dataclass(frozen=True)
class Fillet:
    control: np.ndarray
    weight: float
    circle_radius: float
    circle_weight: float
    upper: bool

    def at(self, t):
        return bezier(self.control, self.weight, t)

    def record(self):
        return {"degree": 2, "knots": [0., 0., 0., 1., 1., 1.],
                "control_points_local_mm": self.control.tolist(), "weights": [1., self.weight, 1.],
                "reference_circle_radius_mm": self.circle_radius, "reference_circle_weight": self.circle_weight}


def make_fillet(setback, weight_ratio, upper):
    level = UPPER_LEVEL if upper else LOWER_LEVEL
    direction = -1. if upper else 1.
    end = np.array([inner(level) + setback, level])

    def radius(y):
        slope = side_slope(y)
        return direction * (y - level) / (1. + direction * slope / np.hypot(1., slope))

    def omega(y):
        return inner(y) + radius(y) / np.hypot(1., side_slope(y)) - end[0]

    middle = 0.5 * HEIGHT
    y = brentq(omega, min(level, middle), max(level, middle), xtol=1.0e-10)
    start = np.array([inner(y), y])
    joint = np.array([start[0] + side_slope(y) * (level - y), level])
    centre = np.array([end[0], level + direction * radius(y)])
    c = np.dot(start - centre, end - centre) / radius(y)**2
    weight = np.sqrt((1. + np.clip(c, -1., 1.)) / 2.)
    return Fillet(np.array([start, joint, end]), float(weight * weight_ratio),
                  float(radius(y)), float(weight), upper)


def fillets(parameters):
    a, b, wa, wb = parameters
    return make_fillet(a, wa, False), make_fillet(b, wb, True)


def added_area(fillet):
    point, tangent = fillet.at((_AREA_Q + 1.) * 0.5)
    return float(np.dot(_AREA_W * 0.5, (point[:, 0] - inner(point[:, 1])) * np.abs(tangent[:, 1])))


def fillet_mass(fillet):
    _, tangent = fillet.at((_AREA_Q + 1.) * 0.5)
    length = np.dot(_AREA_W * 0.5, np.linalg.norm(tangent, axis=1))
    return DENSITY_KG_MM3 * (BRACKET_THICKNESS * added_area(fillet) + BRACKET_FLANGE_AREA * length)


def bracket_mass(parameters):
    return sum(fillet_mass(part) for part in fillets(parameters))


def geometry_record(normal):
    parameters = physical(normal)
    arcs = fillets(parameters)
    return {"normalized": np.asarray(normal, dtype=float).tolist(), "parameters_mm_mm_ratio_ratio": parameters.tolist(),
            "added_bracket_mass_kg": bracket_mass(parameters),
            "arm_added_areas_mm2": [added_area(part) for part in arcs],
            "lower_fillet": arcs[0].record(), "upper_fillet": arcs[1].record()}
