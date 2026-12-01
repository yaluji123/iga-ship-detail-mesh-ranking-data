"""Trimmed cubic-spline membrane and axial flanges for the side transition bracket."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..iga_hatch_opt.bm1 import Axis, D, GAUSS, TRIM, SplinePlane, gauss, interval_points
from .bracket_geometry import (
    BOTTOM_ELEVATION, BRACKET_FLANGE_AREA, BRACKET_THICKNESS, DRAFT, EQUIPMENT_LINE_WIDTH,
    EQUIPMENT_LOADED_LENGTH, EQUIPMENT_PRESSURE,
    HEIGHT, INNER_FLANGE_AREA, LENGTH, LOWER_LEVEL, OUTER_SHELL_THICKNESS,
    PLATFORM_FLANGE_AREA, PLATFORM_THICKNESS, SIDE_THICKNESS, TRIBUTARY_WIDTH,
    UPPER_LEVEL, WEB_WIDTH, crossing, fillets, hydrostatic, inner, outer, physical,
    roots_in_segment, side_crossings, side_slope,
)


def unique_cuts(values, start, end):
    values = np.asarray(values)
    cuts = np.sort(np.r_[start, values[(values > start) & (values < end)], end])
    return cuts[np.r_[True, np.diff(cuts) > 1.0e-11]]


def offset_arc(part, offset, parameter):
    edge, tangent = part.at(parameter)
    tangent = tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)
    normal = (-1. if part.upper else 1.) * np.stack((tangent[..., 1], -tangent[..., 0]), axis=-1)
    return edge + offset * normal


def probes(parts, count):
    points = []
    for part in parts:
        parameter = (np.arange(count) + 0.5) / count
        y_side = part.control[0, 1] + (-1. if part.upper else 1.) * np.array([12., 30., 60.])
        to_platform = part.control[2] + np.column_stack((np.array([12., 30., 60.]),
                                                        np.full(3, 12. if part.upper else -12.)))
        points.extend((offset_arc(part, 12., parameter), offset_arc(part, 35., parameter),
                       np.column_stack((inner(y_side) - 12., y_side)), to_platform))
    return np.concatenate(points)


def von_mises(stress):
    sx, sy, shear = np.moveaxis(stress, -1, 0)
    return np.sqrt(np.maximum(0., sx**2 - sx * sy + sy**2 + 3. * shear**2))


@dataclass
class BracketResponse:
    stress: np.ndarray
    jacobian: np.ndarray | None
    probes_mm: np.ndarray
    reaction_error: float
    residual: float
    frame_tip_mm: np.ndarray
    strain_energy_n_mm: np.ndarray
    free_dofs: int
    seconds: float
    recovered_stress: np.ndarray | None = None


class BracketIGA(SplinePlane):
    def __init__(self, spacing, probe_count=31, *, x_splits=(), platform_c0=False):
        if not np.isfinite(spacing) or spacing <= 0 or probe_count < 3:
            raise ValueError("Supply a positive spacing and at least three probes per arc.")
        self.x = Axis(LENGTH, x_splits, (), spacing)
        dry_level = DRAFT - BOTTOM_ELEVATION
        platform_jumps = (LOWER_LEVEL, UPPER_LEVEL) if platform_c0 else ()
        self.y = Axis(HEIGHT, (LOWER_LEVEL, UPPER_LEVEL, dry_level), platform_jumps, spacing)
        self.count = self.x.count * self.y.count
        self.probe_count = int(probe_count)
        self.size = 2 * self.count
        zeros = np.arange(self.x.count) * self.y.count
        self.fixed = np.r_[zeros, self.count + zeros]
        x_cuts = self.x.edges[1:-1]
        self.outer_cuts = side_crossings(x_cuts, 0.)
        self.inner_cuts = side_crossings(x_cuts, WEB_WIDTH)
        self.side_segments = unique_cuts(np.r_[self.y.edges, self.outer_cuts, self.inner_cuts], 0., HEIGHT)
        yq, yw = gauss(self.side_segments[:-1], self.side_segments[1:], TRIM)
        self.base = self.strip(outer(yq), inner(yq), yq, yw, SIDE_THICKNESS)
        for low, high in ((0., LOWER_LEVEL), (UPPER_LEVEL, HEIGHT)):
            cuts = unique_cuts(self.side_segments, low, high)
            yq, yw = gauss(cuts[:-1], cuts[1:], TRIM)
            self.base += self.strip(inner(yq), np.full_like(yq, LENGTH), yq, yw, PLATFORM_THICKNESS)

        self.force = np.zeros((self.size, 2))
        yq, yw = gauss(self.side_segments[:-1], self.side_segments[1:], TRIM)
        yq, yw = yq.ravel(), yw.ravel()
        slope = side_slope(yq)
        speed = np.hypot(slope, 1.)
        for section, curve in ((OUTER_SHELL_THICKNESS * TRIBUTARY_WIDTH, outer), (INNER_FLANGE_AREA, inner)):
            self.base += self.rod(curve(yq), yq, slope / speed, 1. / speed, yw * speed, section)
        p = self.values(outer(yq), yq)
        line_force = hydrostatic(yq) * TRIBUTARY_WIDTH * yw
        self.force[:self.count, 0] = p.T @ line_force
        self.force[self.count:, 0] = p.T @ (-slope * line_force)
        for level in (0., HEIGHT):
            xq, xw = self.x.rule(float(outer(level)), LENGTH)
            yq = np.full_like(xq, level)
            self.base += self.rod(xq, yq, 1., 0., xw, PLATFORM_FLANGE_AREA)
            if level == HEIGHT:
                xq, xw = self.x.rule(0., EQUIPMENT_LOADED_LENGTH)
                self.force[self.count:, 1] = self.values(xq, np.full_like(xq, level)).T @ (
                    -xw * EQUIPMENT_PRESSURE * EQUIPMENT_LINE_WIDTH)
        self.tip = self.values(np.array([LENGTH]), np.array([HEIGHT]))
        self.resultants = self.force.reshape(2, self.count, 2).sum(axis=1)

    def values(self, x, y):
        ix, vx, _ = self.x.at(x)
        iy, vy, _ = self.y.at(y)
        ids = (ix[:, :, None] * self.y.count + iy[:, None, :]).ravel()
        indptr = np.arange(len(ix) + 1) * ix.shape[1] * iy.shape[1]
        data = (vx[:, :, None] * vy[:, None, :]).ravel()
        return sparse.csr_matrix((data, ids, indptr), shape=(len(x), self.count))

    def strip(self, left, right, y, wy, thick):
        # Each parametric segment is split at intersections with span edges.
        # The same set of horizontal cells is active over all Gauss points in that segment.
        mid = y.shape[1] // 2
        a, b = self.x.edges[:-1], self.x.edges[1:]
        rows, cells = np.nonzero((left[:, mid, None] < b) & (right[:, mid, None] > a))
        low = np.maximum(left[rows, :], a[cells, None])
        high = np.minimum(right[rows, :], b[cells, None])
        if np.min(high - low) < -1.0e-7:
            raise ArithmeticError("A cut-cell span changed inside a trim integration segment.")
        xq, wx = gauss(low, np.maximum(low, high), GAUSS)
        yq = np.broadcast_to(y[rows, :, None], xq.shape)
        return self.membrane(xq, yq, wx * wy[rows, :, None] * thick)

    def arc_segments(self, part):
        controls = part.control
        x0, x1 = controls[:, 0].min(), controls[:, 0].max()
        y0, y1 = controls[:, 1].min(), controls[:, 1].max()
        x_faces = self.x.edges[(self.x.edges > x0) & (self.x.edges < x1)]
        y_faces = np.r_[self.y.edges, self.inner_cuts]
        y_faces = y_faces[(y_faces > y0) & (y_faces < y1)]
        cuts = []
        for points, component in ((x_faces, 0), (y_faces, 1)):
            for level in points:
                cuts.extend(crossing(controls, part.weight, level, component))
        return unique_cuts(np.asarray(cuts), 0., 1.)

    def variable(self, parts):
        matrix = sparse.csr_matrix((self.size, self.size))
        for part in parts:
            cuts = self.arc_segments(part)
            t, wt = gauss(cuts[:-1], cuts[1:], TRIM)
            x_y, tangent = part.at(t)
            x, y = x_y[..., 0], x_y[..., 1]
            matrix += self.strip(inner(y), x, y, wt * np.abs(tangent[..., 1]), BRACKET_THICKNESS)
            speed = np.linalg.norm(tangent, axis=-1)
            t_hat = (tangent / speed[..., None]).reshape(-1, 2)
            matrix += self.rod(x.ravel(), y.ravel(), t_hat[:, 0], t_hat[:, 1],
                               (wt * speed).ravel(), BRACKET_FLANGE_AREA)
        return matrix

    def observe(self, xy):
        gx, gy = self.gradients(xy[:, 0], xy[:, 1])
        return sparse.vstack([
            sparse.hstack((D[0, 0] * gx, D[0, 1] * gy)),
            sparse.hstack((D[1, 0] * gx, D[1, 1] * gy)),
            sparse.hstack((D[2, 2] * gy, D[2, 2] * gx)),
        ], format="csr")

    def offset_cuts(self, part, offset):
        """Find knot crossings on each monotone branch of the offset fillet."""
        cuts = []
        w1, w2 = 2. * (part.weight - 1.), 2. * (1. - part.weight)
        for axis, knots in enumerate((self.x.edges, self.y.edges)):
            a, b, c = part.control[:, axis] * np.array([1., part.weight, 1.])
            n1, n2 = 2. * (b - a), a - 2. * b + c
            turns = roots_in_segment((n1 - a*w1, 2.*(n2 - a*w2), n2*w1 - n1*w2))
            intervals = unique_cuts(turns, 0., 1.)
            cuts.extend(intervals[1:-1])
            for start, end in zip(intervals[:-1], intervals[1:], strict=True):
                samples = offset_arc(part, offset, np.linspace(start, end, 21))[:, axis]
                first, last = samples[0], samples[-1]
                direction = 1. if last > first else -1.
                if np.any(direction * np.diff(samples) < -1.e-9):
                    raise ArithmeticError("An offset crosses a coordinate turn outside the fillet branches.")
                targets = knots[(knots > min(first, last)) & (knots < max(first, last))]
                if not len(targets):
                    continue
                left, right = np.full_like(targets, start), np.full_like(targets, end)
                for _ in range(43):
                    centre = .5 * (left + right)
                    values = offset_arc(part, offset, centre)[:, axis]
                    lower = direction * (values - targets) < 0.
                    left, right = np.where(lower, centre, left), np.where(lower, right, centre)
                cuts.extend(.5 * (left + right))
        return unique_cuts(cuts, 0., 1.)

    def span_paths(self, parts, sample_count):
        """Use the former offset arcs and the finite 12–60 mm toe gauge segments."""
        paths = {}
        side_cuts = np.r_[self.y.edges, side_crossings(self.x.edges[1:-1], WEB_WIDTH - 12.)]
        for part in parts:
            name = "upper" if part.upper else "lower"
            for offset in (12., 35.):
                t = interval_points(self.offset_cuts(part, offset), sample_count)
                paths[f"{name}_arc_{offset:g}"] = offset_arc(part, offset, t)
            direction = -1. if part.upper else 1.
            low, high = sorted(part.control[0, 1] + direction * np.array([12., 60.]))
            yy = interval_points(unique_cuts(side_cuts, low, high), sample_count)
            paths[f"{name}_side_toe"] = np.column_stack((inner(yy) - 12., yy))
            end_x, end_y = part.control[-1]
            xx = interval_points(unique_cuts(self.x.edges, end_x + 12., end_x + 60.), sample_count)
            paths[f"{name}_platform_toe"] = np.column_stack((xx, np.full_like(xx, end_y - direction * 12.)))
        return paths

    def evaluate(self, normal, sensitivities=False, step=2.0e-3, *, sample_count=None, recovery_count=None,
                 span_points=None):
        started = perf_counter()
        normal = np.asarray(normal, dtype=float)
        if normal.shape != (4,) or not np.isfinite(normal).all() or np.any(np.abs(normal) > 1.0 + 1.0e-10):
            raise ValueError("Supply four finite normalized parameters inside the design box.")
        if recovery_count is not None and span_points is not None:
            raise ValueError("Choose either uniform arc recovery or within-interval recovery.")
        parts = fillets(physical(normal))
        matrix = (self.base + self.variable(parts)).tocsr()
        diagonal = matrix.diagonal()
        free = diagonal > diagonal.max() * 1.0e-12
        free[self.fixed] = False
        free = np.flatnonzero(free)
        scales = 1. / np.sqrt(diagonal[free])
        sub = matrix[free][:, free]
        factor = splu(sub.multiply(scales[:, None]).multiply(scales[None, :]).tocsc())

        def solve(rhs):
            u = np.zeros_like(rhs)
            u[free] = scales[:, None] * factor.solve(scales[:, None] * rhs[free])
            return u

        state = solve(self.force)
        r = matrix @ state - self.force
        force_norm = np.linalg.norm(self.resultants, axis=0)
        clamp = r[self.fixed].reshape(2, len(self.fixed) // 2, 2).sum(axis=1)
        force_error = float(np.max(np.linalg.norm(self.resultants + clamp, axis=0) / force_norm))
        residual = float(np.max(np.linalg.norm(r[free], axis=0) / np.linalg.norm(self.force, axis=0)))
        count = self.probe_count if sample_count is None else sample_count
        if count < 3:
            raise ValueError("Use at least three stress probes per arc.")
        xy = probes(parts, count)
        observation = self.observe(xy)

        def by_probe(field):
            return field.reshape(3, -1, 2).transpose(2, 1, 0).reshape(2, -1)

        jacobian = None
        if sensitivities:
            columns = []
            for delta in step * np.eye(4):
                high, low = fillets(physical(normal + delta)), fillets(physical(normal - delta))
                rhs = -((self.variable(high) - self.variable(low)) @ state) / (2. * step)
                recovery_derivative = (self.observe(probes(high, count))
                                       - self.observe(probes(low, count))) / (2. * step)
                columns.append(by_probe(observation @ solve(rhs) + recovery_derivative @ state))
            jacobian = np.stack(columns, axis=-1)
        tip = np.vstack((self.tip @ state[:self.count], self.tip @ state[self.count:]))
        measured = by_probe(observation @ state)
        recovered = None
        if recovery_count is not None:
            if recovery_count < 3:
                raise ValueError("Use at least three recovery probes per arc.")
            recovered = by_probe(self.observe(probes(parts, recovery_count)) @ state)
        elif span_points is not None:
            local = np.concatenate(list(self.span_paths(parts, span_points).values()))
            recovered = np.concatenate((measured, by_probe(self.observe(local) @ state)), axis=1)
        return BracketResponse(measured, jacobian, xy, force_error, residual,
                               tip, 0.5 * np.sum(state * self.force, axis=0), len(free), perf_counter() - started,
                               recovered)
