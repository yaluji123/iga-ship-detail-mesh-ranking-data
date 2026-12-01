"""Parameterize two crossing slots and reproduce the archived projected IGA model."""

from copy import copy
from dataclasses import dataclass
from importlib import import_module
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse


NOMINAL = (64.0, 170.0, 25.0)
START = (67.0, 170.0, 25.0)
LOWER = np.array([64.0, 166.0, 19.0])
UPPER = np.array([76.0, 180.0, 31.0])
GAUGE_DEPTH = 160.0
GAUGE_WIDTH = 54.0
AREA_CAP = 12521.8623
DEFAULT_SPANS = 3
DEFAULT_EDITED = (0, 6)


def two_opening_layout(spans, design_slots=None):
    """Validate the layout of a symmetric, repeated-span deck with two edits."""
    if type(spans) is not int or spans < 3 or spans % 2 != 1:
        raise ValueError("Use an odd span count of at least three for the deck half-model.")
    slots = (0, 3*(spans-1)) if design_slots is None else tuple(design_slots)
    if len(slots) != 2 or len(set(slots)) != 2 or any(
            type(i) is not int or not 0 <= i < 3*spans for i in slots):
        raise ValueError("Select two distinct opening indices inside the deck model.")
    return spans, slots


def archived_layout(archive):
    """Read the physical layout, including early archives of the three-span case."""
    levels = []
    for grid in (archive["coarse"], archive["fine"]):
        if "spans" not in grid and "design_slots" not in grid:
            levels.append((DEFAULT_SPANS, DEFAULT_EDITED))
        elif "spans" in grid and "design_slots" in grid:
            levels.append(two_opening_layout(grid["spans"], grid["design_slots"]))
        else:
            raise ValueError("An explicit layout must declare its span count and two edited indices.")
    if levels[0] != levels[1]:
        raise ValueError("The two grid archives must refer to the same physical layout and edit order.")
    return levels[0]


def geometry_metrics(parameters):
    """The slot uses (width, depth, radius) in mm."""
    values = np.asarray(parameters, dtype=float)
    if values.ndim < 1 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("Slot parameters must contain finite width, depth and radius.")
    width, depth, radius = np.moveaxis(values, -1, 0)
    if (np.any(radius <= 0) or np.any(width <= 2 * radius)
            or np.any(depth < GAUGE_DEPTH) or np.any(depth <= radius)):
        raise ValueError("The slot contour is outside the gauge model.")
    height = np.maximum(0.0, GAUGE_DEPTH - depth + radius)
    gauge = width - 2.0 * radius + 2.0 * np.sqrt(radius**2 - height**2)
    area = width * depth - (2.0 - np.pi / 2.0) * radius**2
    return gauge, area


def admissible(parameters):
    values = np.asarray(parameters, dtype=float)
    gauge, area = geometry_metrics(values)
    return ((values >= LOWER).all(axis=-1) & (values <= UPPER).all(axis=-1)
            & (gauge >= GAUGE_WIDTH - 1.0e-9) & (area <= AREA_CAP + 1.0e-8))


def pressure_vertices(lengths, lower=0.5, upper=1.5):
    """Vertices with the same total pressure force as a uniform unit load."""
    lengths = np.asarray(lengths, dtype=float)
    if (lengths.ndim != 1 or not np.isfinite(lengths).all() or np.any(lengths <= 0)
            or not 0 <= lower < 1 < upper):
        raise ValueError("Pressure intervals and bounds are invalid.")
    vertices = []
    for free_column in range(len(lengths)):
        fixed = np.flatnonzero(np.arange(len(lengths)) != free_column)
        for values in product((lower, upper), repeat=len(fixed)):
            row = np.empty_like(lengths)
            row[fixed] = values
            row[free_column] = (lengths.sum() - lengths[fixed] @ row[fixed]) / lengths[free_column]
            if lower - 1.0e-12 <= row[free_column] <= upper + 1.0e-12:
                vertices.append(np.clip(row, lower, upper))
    return np.unique(np.round(vertices, 13), axis=0)


def von_mises(stresses):
    """Plane stress, with the stress components on the last axis."""
    sx, sy, txy = np.moveaxis(np.asarray(stresses, dtype=float), -1, 0)
    return np.sqrt(sx * sx - sx * sy + sy * sy + 3.0 * txy * txy)


def stress_profiles(modes, cases):
    # The final mode axis is the only axis mixed by the applied loads.
    return von_mises(np.einsum("...scb,lb->...lsc", modes, cases, optimize=True))


def archive_modules(directory):
    """Load the byte-preserved solver modules from an explicit local directory."""
    directory = Path(directory).resolve(strict=True)
    names = (
        "chianese_crossing_slot", "chianese_projected_web_reanalysis",
        "chianese_continuous_deck", "optimize_chianese_crossing_slot",
        "terdalkar_iga_local_response", "pardiso_reanalysis_factors",
    )
    sys.path.insert(0, str(directory))
    try:
        modules = [import_module(name) for name in names]
    finally:
        sys.path.pop(0)
    for module in modules:
        if Path(module.__file__).resolve().parent != directory:
            raise ImportError(f"{module.__name__} did not load from {directory}")
    return modules


def local_region(projected, index):
    """View the archived one-slot assembly on a different set of physical indices."""
    region = copy(projected)
    region.model = copy(projected.model)
    region.model.slot_spans = [projected.model.slot_spans[index]]
    region.u = region.model.active = region.model.changed_dofs()
    x_labels = region.x.ids[region.model.slot_spans[0]].ravel()
    d_labels = region.d.ids[region.model.band_spans].ravel()
    region.z = np.unique(region.p[x_labels[:, None], d_labels])
    region.work = np.r_[region.u, region.nu + region.z, region.nu + region.np + region.z]
    region.restriction = region.model.transform[:, region.u].tocsr()
    return region


@dataclass(frozen=True)
class DeckState:
    shapes: np.ndarray
    modes: np.ndarray
    stations_mm: np.ndarray
    residuals: np.ndarray
    seconds: float


@dataclass(frozen=True)
class ConfirmedReference:
    source: Path
    spans: int
    slots: tuple[int, int]
    spacing: float
    pressure_cuts_mm: np.ndarray
    slot_centres_mm: np.ndarray
    state: DeckState


class DeckOracle:
    """Full projected-shell analysis with changed geometry in multiple slots."""

    def __init__(self, source, spacing, *, spans=DEFAULT_SPANS, design_slots=DEFAULT_EDITED,
                 shifted=True, pressures=None, engine="full"):
        begin = perf_counter()
        if engine not in ("full", "condensed"):
            raise ValueError("Specify a complete or condensed analysis engine.")
        self.engine = engine
        crossing, mechanics, deck, probes, linear, backend = archive_modules(source)
        self.backend = backend
        self.spacing = spacing
        self.shifted = shifted
        self.design_slots = tuple(design_slots)
        length, centres, pads, bearings = deck.geometry(spans)
        if (not self.design_slots or len(set(self.design_slots)) != len(self.design_slots)
                or any(i < 0 or i >= len(centres) for i in self.design_slots)):
            raise ValueError("Select distinct existing slot indices.")
        beam = crossing.Model(1050.0, spacing, 3.0, web_shear=0.0, length=length,
                              stations=centres, pads=pads, editable=self.design_slots)
        self.projected = pg = mechanics.ProjectedDeck(spacing, model=beam)
        self.slot_model = crossing.Slot
        self.stress_matrix = crossing.PLANE
        self.root_samples = probes.sample_rounded_root
        self.strain_cases = mechanics.strain_cases
        self.regions = [local_region(pg, i) for i in range(len(pg.model.slots))]
        self.centres = np.array(centres)
        self.work = np.unique(np.concatenate([r.work for r in self.regions]))
        self.maps = [np.searchsorted(self.work, region.work) for region in self.regions]
        n = len(self.work)

        fixed = pg.base.mixed(shifted)
        self.order = np.r_[np.setdiff1d(np.arange(pg.n), self.work), self.work]
        fixed = fixed[self.order, :][:, self.order]
        stencil = sparse.csr_matrix((n, n))
        for index in self.design_slots:
            pattern = self.regions[index].symbolic()
            if shifted:
                blocks = pattern.mixed(pattern=True)
            else:
                b, h, g, c = pattern.displacement, pattern.mass, pattern.bulk, pattern.trace
                blocks = sparse.bmat([[b, g.T + c, g.T], [g, h, None], [c.T, None, h]], format="csr")
            stencil += mechanics.place(blocks, self.maps[index], n)
        self.stencil = backend.canonical(stencil)
        self.keys = backend.positions(self.stencil)[1]
        self.place = mechanics.place
        first_break = crossing.STATIONS[1] - 100.0
        self.cuts = np.unique(np.r_[0.0, first_break, bearings, first_break + length
                                   - crossing.HALF_SPAN, length])
        basis = np.column_stack([pg.model.pressure_load(left, right)
                                 for left, right in zip(self.cuts[:-1], self.cuts[1:], strict=True)])
        if not np.allclose(basis.sum(axis=1), pg.model.load, atol=1e-8, rtol=2e-12):
            raise ArithmeticError("The load basis does not reconstruct the uniform load.")
        self.pressure_scale_kpa = crossing.PRESSURE * 1000.0
        if pressures is None:
            case_loads = basis
        else:
            requested = np.asarray(pressures, dtype=float)
            if (requested.ndim != 2 or requested.shape[1] != basis.shape[1]
                    or not requested.size or not np.isfinite(requested).all()):
                raise ValueError("Provide one pressure multiplier per physical interval.")
            # The second path integrates the requested pressure before solving.
            case_loads = basis @ requested.T
        forces = pg.model.transform.T @ case_loads
        mixed_loads = np.vstack((forces, np.zeros((2 * pg.np, forces.shape[1]))))
        self.rhs = mixed_loads[self.order]
        if engine == "full":
            self.factor = linear.FixedGraphSolve(fixed, self.stencil, pg.n - n, backend, signed_diagonal=True)
        else:
            from .condensed import CondensedGraph

            edited = np.unique(np.concatenate([self.maps[i] for i in self.design_slots]))
            witness = self.slot_stiffness(self.projected.model.slots)
            self.factor = CondensedGraph(fixed, self.stencil, pg.n - n, edited, witness, self.rhs,
                                         backend, linear.FixedGraphSolve, mechanics.ColumnExterior)
        self.preparation_seconds = perf_counter() - begin

    def close(self):
        self.factor.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def evaluate(self, parameters):
        start = perf_counter()
        values = np.asarray(parameters, dtype=float)
        if values.shape != (len(self.design_slots), 3) or not np.all(admissible(values)):
            raise ValueError("Provide an admissible width, depth and radius for each editable slot.")
        shapes = list(self.projected.model.slots)
        for index, (width, depth, radius) in zip(self.design_slots, values, strict=True):
            shapes[index] = self.slot_model(self.centres[index], width, depth, radius)
        local = self.slot_stiffness(shapes)

        observations, coordinates = [], []
        for region, shape, mapping in zip(self.regions, shapes, self.maps, strict=True):
            x, d, _ = self.root_samples(shape)
            coordinates.append(np.column_stack((x, d)))
            observations.append(self.place_rectangular(region.sample(x, d, self.shifted), mapping))
        sample = sparse.vstack(observations, format="csr")
        strains, _ = self.factor.solve(local, self.rhs, sample)
        # Each slot contributes its own three component-major blocks.
        strains = np.stack([self.strain_cases(part) for part in np.split(strains, len(shapes))])
        stresses = (strains @ self.stress_matrix).transpose(0, 2, 3, 1)
        if not np.isfinite(stresses).all():
            raise ArithmeticError("The recovered stress is nonfinite.")
        return DeckState(values.copy(), stresses, np.asarray(coordinates),
                         self.factor.state_residuals.copy(), perf_counter() - start)

    def slot_stiffness(self, shapes):
        local = sparse.csr_matrix(self.stencil.shape)
        for index in self.design_slots:
            current = self.regions[index].current(shapes[index]).mixed(self.shifted)
            local += self.place(current, self.maps[index], self.stencil.shape[0])
        return self.backend.align(local, self.stencil, self.keys)

    def place_rectangular(self, matrix, mapping):
        rows = matrix.tocoo()
        return sparse.csr_matrix((rows.data, (rows.row, mapping[rows.col])),
                                 shape=(matrix.shape[0], len(self.work)))
