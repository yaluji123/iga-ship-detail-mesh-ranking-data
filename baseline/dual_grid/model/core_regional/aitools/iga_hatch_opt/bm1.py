"""Trimmed spline membrane model of SSC-387/SSC-475 BM-1 (mm, N, MPa)."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu

from . import geometry as quadratic_geometry
from .geometry import INSERT_BOTTOM, INSERT_LEFT, OPEN_X, OPEN_Y


LENGTH, HEIGHT = 2600.0, 1600.0
INSERT_RIGHT, INSERT_TOP = 1600., 900.
STIFFENER_X, STIFFENER_Y = 1900., 1200.
DECK_T, INSERT_T, STIFF_A, PROBE_A = 10., 20., 1575., 1.
E, NU, TRACTION = 207000., 0.3, 100.
D = E / (1. - NU**2) * np.array([[1., NU, 0.], [NU, 1., 0.], [0., 0., (1. - NU) / 2.]])
P = 3
GAUSS = leggauss(P + 1)
TRIM = leggauss(10)


def gauss(left, right, rule=GAUSS):
    nodes, weights = rule
    half = 0.5 * (np.asarray(right) - left)
    return (0.5 * (np.asarray(left) + right)[..., None] + half[..., None] * nodes,
            half[..., None] * weights)


def interval_points(cuts, sample_count):
    """Use clustered points and approach each endpoint from inside its interval."""
    if sample_count < 3:
        raise ValueError("Use at least three recovery points in each interval.")
    stations = .5 * (1. - np.cos(np.linspace(0., np.pi, sample_count)))
    stations = np.clip(stations, 1.e-7, 1. - 1.e-7)
    return (cuts[:-1, None] + np.diff(cuts)[:, None] * stations).ravel()


class Axis:
    """Local polynomial B-spline evaluation with C0 at material and rod lines."""

    def __init__(self, length, breaks, jumps, spacing):
        limits = [0., *breaks, length]
        pieces = [np.linspace(left, right, int(np.ceil((right - left) / spacing)) + 1)[:-1]
                  for left, right in zip(limits[:-1], limits[1:])]
        self.edges = np.r_[np.concatenate(pieces), length]
        self.steps = np.diff(self.edges)
        repeats = np.ones(len(self.edges), dtype=int)
        repeats[np.isin(self.edges, jumps)] = P
        repeats[[0, -1]] = P + 1
        knots = np.repeat(self.edges, repeats)
        self.count = len(knots) - P - 1
        self.basis = BSpline(knots, np.eye(self.count), P, extrapolate=False)
        self.ids = np.cumsum(repeats)[:-1, None] - P - 1 + np.arange(P + 1)
        sample = (np.arange(P + 1) + 0.5) / (P + 1)
        weights = np.linalg.inv(np.polynomial.polynomial.polyvander(sample, P))
        values = np.stack([np.take_along_axis(self.basis(self.edges[:-1] + self.steps * t),
                                             self.ids, axis=1) for t in sample], axis=-1)
        self.polynomial = values @ weights.T

    def at(self, x):
        span = np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.steps) - 1)
        local = ((x - self.edges[span]) / self.steps[span])[:, None]
        a, b, c, d = np.moveaxis(self.polynomial[span], -1, 0)
        return (self.ids[span], a + local * (b + local * (c + local * d)),
                (b + local * (2. * c + 3. * local * d)) / self.steps[span, None])

    def rule(self, lo, hi):
        inner = self.edges[(self.edges > lo) & (self.edges < hi)]
        cuts = np.r_[lo, inner, hi]
        q, w = gauss(cuts[:-1], cuts[1:])
        return q.ravel(), w.ravel()

    def moments(self, lo, hi):
        q, w = self.rule(lo, hi)
        ids, values, deriv = self.at(q)
        rows = np.broadcast_to(np.arange(len(q))[:, None], ids.shape).ravel()
        size = len(q), self.count
        phi = sparse.csr_matrix((values.ravel(), (rows, ids.ravel())), shape=size)
        grad = sparse.csr_matrix((deriv.ravel(), (rows, ids.ravel())), shape=size)
        return (phi.T @ phi.multiply(w[:, None]), grad.T @ grad.multiply(w[:, None]),
                grad.T @ phi.multiply(w[:, None]))


def membrane_blocks(mxx, mxy, mzz, mzx):
    xx = D[0, 0] * mxx + D[2, 2] * mzz
    yy = D[2, 2] * mxx + D[1, 1] * mzz
    xy = D[0, 1] * mxy + D[2, 2] * mzx
    return sparse.bmat([[xx, xy], [xy.T, yy]], format="csr")


@dataclass
class Response:
    stress: np.ndarray
    jacobian: np.ndarray | None
    force_error: float
    residual: float
    edge_ux: np.ndarray
    free_dofs: int
    seconds: float
    recovered_stress: np.ndarray | None = None


class SplinePlane:
    """Assembly operators shared by trimmed plane-stress spline models."""

    def gradients(self, x, y):
        ix, vx, dx = self.x.at(np.asarray(x).ravel())
        iy, vy, dy = self.y.at(np.asarray(y).ravel())
        ids = (ix[:, :, None] * self.y.count + iy[:, None, :]).ravel()
        ptr = np.arange(len(ix) + 1) * (P + 1)**2
        size = len(ix), self.count
        gx = sparse.csr_matrix(((dx[:, :, None] * vy[:, None, :]).ravel(), ids, ptr), shape=size)
        gy = sparse.csr_matrix(((vx[:, :, None] * dy[:, None, :]).ravel(), ids, ptr), shape=size)
        return gx, gy

    def membrane(self, x, y, measure):
        gx, gy = self.gradients(x, y)
        wx = gx.multiply(measure.ravel()[:, None]).tocsr()
        wy = gy.multiply(measure.ravel()[:, None]).tocsr()
        cross = gx.T @ wy
        return membrane_blocks(gx.T @ wx, cross, gy.T @ wy, cross.T)

    def tangent_map(self, x, y, tx, ty):
        gx, gy = self.gradients(x, y)
        return sparse.hstack((gx.multiply(np.asarray(tx * tx)[..., None])
                              + gy.multiply(np.asarray(tx * ty)[..., None]),
                              gx.multiply(np.asarray(tx * ty)[..., None])
                              + gy.multiply(np.asarray(ty * ty)[..., None])), format="csr")

    def rod(self, x, y, tx, ty, measure, section):
        b = self.tangent_map(x, y, tx, ty)
        return E * section * (b.T @ b.multiply(measure[:, None])).tocsr()


class BM1(SplinePlane):
    def __init__(self, spacing, corner_count=121, straight_count=45, *, geometry=quadratic_geometry):
        if not np.isfinite(spacing) or spacing <= 0.:
            raise ValueError("Supply a finite positive spline spacing.")
        self.x = Axis(LENGTH, (INSERT_LEFT, 765., OPEN_X, INSERT_RIGHT, STIFFENER_X),
                      (INSERT_LEFT, INSERT_RIGHT, STIFFENER_X), spacing)
        self.y = Axis(HEIGHT, (260., INSERT_BOTTOM, OPEN_Y, INSERT_TOP, STIFFENER_Y),
                      (INSERT_BOTTOM, INSERT_TOP, STIFFENER_Y), spacing)
        self.count = self.x.count * self.y.count
        self.corner_count = corner_count
        self.straight_count = straight_count
        self.geometry = geometry

        self.base = (
            DECK_T * (self.rectangle(0., LENGTH, OPEN_Y, HEIGHT)
                      + self.rectangle(OPEN_X, LENGTH, 0., OPEN_Y))
            + (INSERT_T - DECK_T) * (
                self.rectangle(INSERT_LEFT, INSERT_RIGHT, OPEN_Y, INSERT_TOP)
                + self.rectangle(OPEN_X, INSERT_RIGHT, INSERT_BOTTOM, OPEN_Y))
        )
        q, w = self.x.rule(0., LENGTH)
        self.base += self.rod(q, np.full_like(q, STIFFENER_Y), 1., 0., w, STIFF_A)
        q, w = self.y.rule(0., STIFFENER_Y)
        self.base += self.rod(np.full_like(q, STIFFENER_X), q, 0., 1., w, STIFF_A)

        self.fixed = np.r_[np.arange(self.y.count),
                           self.count + np.arange(self.x.count) * self.y.count,
                           self.count + (np.arange(self.x.count) + 1) * self.y.count - 1]
        self.force = np.zeros((2 * self.count, 2))
        q, w = self.y.rule(0., HEIGHT)
        self.force[self.count - self.y.count:self.count, 0] = TRACTION * DECK_T * (w @ self.y.basis(q))
        self.force[self.count - self.y.count:self.count, 1] = TRACTION * STIFF_A * self.y.basis(STIFFENER_Y)

    def rectangle(self, x0, x1, y0, y1):
        mx, sx, dx = self.x.moments(x0, x1)
        my, sy, dy = self.y.moments(y0, y1)
        return membrane_blocks(sparse.kron(sx, my), sparse.kron(dx, dy.T),
                               sparse.kron(mx, sy), sparse.kron(dx.T, dy))

    def cut_stiffness(self, parameters, cuts):
        # The base covers x >= OPEN_X or y >= OPEN_Y. Fill only the retained fillet.
        t, wt = gauss(cuts[:-1], cuts[1:], TRIM)
        x, y, dx, _ = self.geometry.arc(parameters, t)
        j = np.flatnonzero((self.y.edges[1:] > OPEN_Y - parameters[1])
                           & (self.y.edges[:-1] < OPEN_Y))
        strip, span = np.nonzero(np.max(y, axis=1)[:, None] < self.y.edges[j + 1])
        span = j[span]
        lo = np.maximum(y[strip], self.y.edges[span, None])
        hi = self.y.edges[span + 1, None]
        yq, yw = gauss(lo, hi)
        xq = np.broadcast_to(x[strip, :, None], yq.shape)
        thick = np.where(self.y.edges[span] >= INSERT_BOTTOM, INSERT_T, DECK_T)
        weights = yw * (wt[strip] * dx[strip] * thick[:, None])[:, :, None]
        return self.membrane(xq, yq, weights)

    def edge_stiffness(self, parameters, cuts):
        rx, ry = parameters[:2]
        x1, w1 = self.x.rule(0., OPEN_X - rx)
        y2, w2 = self.y.rule(0., OPEN_Y - ry)
        t, w = gauss(cuts[:-1], cuts[1:], TRIM)
        x, y, dx, dy = self.geometry.arc(parameters, t.ravel())
        speed = np.hypot(dx, dy)
        return self.rod(np.r_[x1, x, np.full_like(y2, OPEN_X)],
                        np.r_[np.full_like(x1, OPEN_Y), y, y2],
                        np.r_[np.ones_like(x1), dx / speed, np.zeros_like(y2)],
                        np.r_[np.zeros_like(x1), dy / speed, -np.ones_like(y2)],
                        np.r_[w1, w.ravel() * speed, w2], PROBE_A)

    def profile(self, parameters, counts=None):
        counts = (self.corner_count, self.straight_count) if counts is None else counts
        return E * self.tangent_map(*self.geometry.edge_path(parameters, *counts))

    def span_path(self, parameters, cuts, sample_count):
        """Recover the edge inside each knot interval, including both interface limits."""
        def edge_breaks(axis, upper):
            return np.r_[0., axis.edges[(axis.edges > 0.) & (axis.edges < upper)], upper]

        rx, ry = parameters[:2]
        horizontal = interval_points(edge_breaks(self.x, OPEN_X - rx), sample_count)
        vertical = interval_points(edge_breaks(self.y, OPEN_Y - ry), sample_count)
        x, y, dx, dy = self.geometry.arc(parameters, interval_points(cuts, sample_count))
        speed = np.hypot(dx, dy)
        return (np.r_[horizontal, x, np.full_like(vertical, OPEN_X)],
                np.r_[np.full_like(horizontal, OPEN_Y), y, vertical],
                np.r_[np.ones_like(horizontal), dx / speed, np.zeros_like(vertical)],
                np.r_[np.zeros_like(horizontal), dy / speed, -np.ones_like(vertical)])

    def derivative(self, parameters, cuts, step):
        t, w = gauss(cuts[:-1], cuts[1:], TRIM)
        t, w = t.ravel(), w.ravel()
        geometry = self.geometry
        x, y, dx, dy = geometry.arc(parameters, t)
        thick = np.where(y >= INSERT_BOTTOM, INSERT_T, DECK_T)
        for delta in np.diag(geometry.HALF):
            move_x, move_y, _, _ = geometry.arc(parameters + 1.0e-25j * delta, t)
            # The outward normal of the retained material points into the void.
            speed_normal = (dy * move_x.imag - dx * move_y.imag) / 1.0e-25
            volume = self.membrane(x, y, w * thick * speed_normal)
            high, low = parameters + step * delta, parameters - step * delta
            edge_hi = self.edge_stiffness(high, geometry.arc_intervals(high, self.x.edges, self.y.edges))
            edge_lo = self.edge_stiffness(low, geometry.arc_intervals(low, self.x.edges, self.y.edges))
            yield volume + (edge_hi - edge_lo) / (2. * step), (self.profile(high) - self.profile(low)) / (2. * step)

    def evaluate(self, normal, sensitivities=False, step=1.0e-5, *, recovery_counts=None, span_points=None):
        before = perf_counter()
        normal = np.asarray(normal, dtype=float)
        if normal.shape != self.geometry.HALF.shape or not np.isfinite(normal).all() or np.any(np.abs(normal) > 1.0 + 1.0e-10):
            raise ValueError("Supply finite corner coordinates inside the normalized CAD box.")
        if recovery_counts is not None and span_points is not None:
            raise ValueError("Choose either a dense uniform profile or within-span recovery.")
        parameters = self.geometry.physical(normal)
        cuts = self.geometry.arc_intervals(parameters, self.x.edges, self.y.edges)
        matrix = self.base + self.cut_stiffness(parameters, cuts) + self.edge_stiffness(parameters, cuts)
        diagonal = matrix.diagonal()
        free = diagonal > diagonal.max() * 1.0e-12
        free[self.fixed] = False
        free = np.flatnonzero(free)
        scale = 1. / np.sqrt(diagonal[free])
        eq = matrix[free][:, free].tocsc()
        factor = splu(eq.multiply(scale[:, None]).multiply(scale[None, :]).tocsc())
        u = np.zeros_like(self.force)
        u[free] = scale[:, None] * factor.solve(scale[:, None] * self.force[free])
        residual = matrix @ u - self.force
        residual_norm = max(np.linalg.norm(residual[free], axis=0) / np.linalg.norm(self.force, axis=0))
        force_x = self.force[:self.count].sum(axis=0)
        reaction_x = residual[:self.y.count].sum(axis=0)
        force_error = max(np.abs(reaction_x + force_x) / force_x)
        stress = self.profile(parameters)
        jacobian = None
        if sensitivities:
            columns = []
            for stiffness_derivative, stress_derivative in self.derivative(parameters, cuts, step):
                rhs = -(stiffness_derivative @ u)[free]
                du = np.zeros_like(u)
                du[free] = scale[:, None] * factor.solve(scale[:, None] * rhs)
                columns.append((stress @ du + stress_derivative @ u).T)
            jacobian = np.stack(columns, axis=-1)
        y = np.linspace(0., HEIGHT, 251)
        edge_ux = self.y.basis(y) @ u[self.count - self.y.count:self.count, :]
        measured = (stress @ u).T
        recovered = None
        if recovery_counts is not None:
            recovered = (self.profile(parameters, recovery_counts) @ u).T
        elif span_points is not None:
            within = (E * self.tangent_map(*self.span_path(parameters, cuts, span_points)) @ u).T
            recovered = np.concatenate((measured, within), axis=1)
        return Response(measured, jacobian, float(force_error), float(residual_norm), edge_ux,
                        int(len(free)), perf_counter() - before, recovered)
