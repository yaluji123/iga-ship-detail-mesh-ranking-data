"""Nested rational Bézier model with four interior curvature coordinates."""

from math import comb

import numpy as np

from . import geometry as base


DEGREE = 7
NOMINAL = np.r_[base.NOMINAL, np.zeros(4)]
MID = np.r_[base.MID, np.zeros(4)]
HALF = np.r_[base.HALF, np.ones(4)]
AREA_NOMINAL = base.opening_area(base.NOMINAL)
ELEVATE = np.array([[comb(2, j) * comb(DEGREE - 2, k - j) / comb(DEGREE, k)
                     if 0 <= k - j <= DEGREE - 2 else 0.
                     for j in range(3)] for k in range(DEGREE + 1)])
POWERS = {n: np.arange(n + 1) for n in (DEGREE - 1, DEGREE)}
BINOMIAL = {n: np.array([comb(n, i) for i in POWERS[n]]) for n in POWERS}


def physical(normal):
    return MID + HALF * np.asarray(normal)


def normalized(parameters):
    return (np.asarray(parameters) - MID) / HALF


def control_net(parameters):
    """Return the positive weights and the control polygon in the unit corner box."""
    parameters = np.asarray(parameters)
    middle = parameters[2]
    homogeneous = ELEVATE @ np.array([[0., 0., 1.], [middle, 0., middle], [1., 1., 1.]])
    points = homogeneous[:, :2] / homogeneous[:, 2, None]
    gaps = np.diff(points, axis=0)
    before, after = gaps[1:5], gaps[2:6]
    chords = before + after
    normal = np.column_stack((-chords[:, 1], chords[:, 0]))
    bound = .45 * before * after / np.sqrt(before**2 + after**2)
    scale = np.sqrt(np.sum((normal / bound)**2, axis=1))
    points[2:6] += parameters[3:, None] * normal / scale[:, None]
    return points, homogeneous[:, 2]


def bernstein(t, n):
    parameter = np.asarray(t)[..., None]
    k = POWERS[n]
    return BINOMIAL[n] * parameter**k * (1. - parameter)**(n - k)


def arc(parameters, t):
    points, weights = control_net(parameters)
    homogeneous = np.column_stack((points * weights[:, None], weights))
    sample = bernstein(t, DEGREE) @ homogeneous
    slope = DEGREE * (bernstein(t, DEGREE - 1) @ np.diff(homogeneous, axis=0))
    xy = sample[..., :2] / sample[..., 2, None]
    tangent = (slope[..., :2] - xy * slope[..., 2, None]) / sample[..., 2, None]
    rx, ry = parameters[:2]
    return (base.OPEN_X + rx * (xy[..., 0] - 1.), base.OPEN_Y - ry * xy[..., 1],
            rx * tangent[..., 0], -ry * tangent[..., 1])


def opening_area(parameters):
    nodes, weights = base.AREA_RULE
    _, y, dx, _ = arc(parameters, .5 * (1. + nodes))
    return base.OPEN_X * base.OPEN_Y - .5 * np.sum(weights * (base.OPEN_Y - y) * dx)


def area_ratio(normal):
    return opening_area(physical(normal)) / AREA_NOMINAL


def convexity_margins(normal):
    points, _ = control_net(physical(normal))
    edges = np.diff(points, axis=0)
    turn = edges[:-1, 0] * edges[1:, 1] - edges[:-1, 1] * edges[1:, 0]
    length = np.linalg.norm(edges, axis=1)
    return turn / (length[:-1] * length[1:])


def convexity_margin(normal):
    return float(np.min(convexity_margins(normal)))


def arc_intervals(parameters, x_breaks, y_breaks):
    return base.arc_intervals(parameters, x_breaks, y_breaks, curve=arc)


def edge_path(parameters, corner_count, straight_count):
    return base.edge_path(parameters, corner_count, straight_count, curve=arc)


def geometry_record(normal):
    parameters = physical(normal)
    points, weights = control_net(parameters)
    rx, ry = parameters[:2]
    xy = np.column_stack((base.OPEN_X + rx * (points[:, 0] - 1.), base.OPEN_Y - ry * points[:, 1]))
    return {"normalized": list(normal), "parameters": parameters.tolist(), "opening_ratio": float(area_ratio(normal)),
            "area_mm2": float(opening_area(parameters)), "convexity_margin": convexity_margin(normal),
            "degree": DEGREE, "control_points_mm": xy.tolist(), "weights": weights.tolist(),
            "knots": [0.] * (DEGREE + 1) + [1.] * (DEGREE + 1)}
