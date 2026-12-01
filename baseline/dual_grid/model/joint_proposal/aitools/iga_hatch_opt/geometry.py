"""The movable rational-quadratic corner of the SSC BM-1 quarter opening."""

import numpy as np
from numpy.polynomial.legendre import leggauss


OPEN_X = 1200.0
OPEN_Y = 600.0
NOMINAL = np.array([300.0, 300.0, 1.0 / np.sqrt(2.0)])
BOUNDS = np.array([[210.0, 435.0], [180.0, 340.0], [0.54, 0.90]])
MID = BOUNDS.mean(axis=1)
HALF = np.diff(BOUNDS, axis=1).ravel() * 0.5
AREA_RULE = leggauss(24)
PROBE_VERSION = 2
INSERT_LEFT = 600.0
INSERT_BOTTOM = 300.0
SEAM_OFFSETS = np.array([-12., -6., -3., -1.5, 1.5, 3., 6., 12.])


def normalized(physical):
    return (np.asarray(physical) - MID) / HALF


def physical(normal):
    return MID + np.asarray(normal) * HALF


def arc(parameters, t):
    """Return coordinates and tangents for t increasing from top to right."""
    rx, ry, middle_weight = parameters
    a = 1.0 - t
    w = a * a + 2.0 * middle_weight * a * t + t * t
    dw = 2.0 * (1.0 - middle_weight) * (2.0 * t - 1.0)
    x = OPEN_X - rx * a * a / w
    y = OPEN_Y - ry * t * t / w
    dx = rx * (2.0 * a * w + a * a * dw) / w**2
    dy = ry * (t * t * dw - 2.0 * t * w) / w**2
    return x, y, dx, dy


def opening_area(parameters):
    nodes, weights = AREA_RULE
    _, y, dx, _ = arc(parameters, 0.5 * (1.0 + nodes))
    return OPEN_X * OPEN_Y - 0.5 * np.sum(weights * (OPEN_Y - y) * dx)


def area_ratio(normal):
    return opening_area(physical(normal)) / opening_area(NOMINAL)


def area_jacobian(normal):
    return np.array([area_ratio(normal + perturbation).imag / 1.0e-26
                     for perturbation in 1.0e-26j * np.eye(3)])


def inverse_coordinate(parameters, values, component, *, curve=arc):
    """Invert the monotone rational coordinate along the fillet."""
    values = np.asarray(values)
    left = np.zeros_like(values, dtype=float)
    right = np.ones_like(left)
    sense = 1 if component == 0 else -1
    for _ in range(47):
        mid = (left + right) * 0.5
        below = sense * (curve(parameters, mid)[component] - values) < 0.0
        left = np.where(below, mid, left)
        right = np.where(below, right, mid)
    return (left + right) * 0.5


def arc_intervals(parameters, x_breaks, y_breaks, *, curve=arc):
    rx, ry = parameters[:2]
    x = x_breaks[(x_breaks > OPEN_X - rx) & (x_breaks < OPEN_X)]
    y = y_breaks[(y_breaks > OPEN_Y - ry) & (y_breaks < OPEN_Y)]
    t = np.sort(np.r_[0.0, inverse_coordinate(parameters, x, 0, curve=curve),
                      inverse_coordinate(parameters, y, 1, curve=curve), 1.0])
    return t[np.r_[True, np.diff(t) > 1.0e-13]]


def edge_path(parameters, corner_count, straight_count, *, curve=arc):
    """Sample the open edge, with fixed physical gauges beside both thickness steps."""
    rx, ry = parameters[:2]
    ss = (np.arange(straight_count) + 0.5) / straight_count
    t = (np.arange(corner_count) + 0.5) / corner_count
    x, y, dx, dy = curve(parameters, t)
    speed = np.hypot(dx, dy)
    ones, zeros = np.ones_like(ss), np.zeros_like(ss)
    upper_x = INSERT_LEFT + SEAM_OFFSETS
    lower_y = INSERT_BOTTOM + SEAM_OFFSETS
    on_fillet = lower_y > OPEN_Y - ry
    lower_x = np.full_like(lower_y, OPEN_X)
    lower_tx = np.zeros_like(lower_y)
    lower_ty = -np.ones_like(lower_y)
    fillet = inverse_coordinate(parameters, lower_y[on_fillet], 1, curve=curve)
    sx, _, sdx, sdy = curve(parameters, fillet)
    seam_speed = np.hypot(sdx, sdy)
    lower_x[on_fillet] = sx
    lower_tx[on_fillet] = sdx / seam_speed
    lower_ty[on_fillet] = sdy / seam_speed
    return (np.r_[ss * (OPEN_X - rx), x, OPEN_X * ones, upper_x, lower_x],
            np.r_[OPEN_Y * ones, y, (1.0 - ss) * (OPEN_Y - ry), np.full_like(upper_x, OPEN_Y), lower_y],
            np.r_[ones, dx / speed, zeros, np.ones_like(upper_x), lower_tx],
            np.r_[zeros, dy / speed, -ones, np.zeros_like(upper_x), lower_ty])
