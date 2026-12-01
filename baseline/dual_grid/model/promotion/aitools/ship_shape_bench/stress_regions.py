"""Physical regions shared by signed probe forecasts and independent stress recovery."""

from itertools import accumulate

import numpy as np

from ..iga_hatch_opt.geometry import OPEN_X, OPEN_Y, SEAM_OFFSETS
from .bracket_geometry import fillets, physical as bracket_physical
from .bracket_iga import BracketIGA, von_mises


BRACKET_REGIONS = tuple(f"{side}_{path}" for side in ("lower", "upper")
                        for path in ("arc_12", "arc_35", "side_toe", "platform_toe"))
HATCH_REGIONS = ("horizontal_edge", "corner_fillet", "vertical_edge", "upper_interface", "lower_interface")


def probe_sizes(case, archive):
    if case == "bracket":
        n = int(archive["probe_count"])
        return (n, n, 3, 3) * 2
    if case == "hatch_flex":
        s, a = int(archive["straight_count"]), int(archive["corner_count"])
        seam = len(SEAM_OFFSETS)
        return s, a, s, seam, seam
    raise ValueError(f"Unsupported stress-region layout for {case}.")


def regions(case):
    if case == "bracket":
        return BRACKET_REGIONS
    if case == "hatch_flex":
        return HATCH_REGIONS
    raise ValueError(f"Unsupported stress-region layout for {case}.")


def region_slices(sizes):
    return tuple(slice(end - size, end) for size, end in zip(sizes, accumulate(sizes), strict=True))


def recovered_region_peaks(grid, x, response, count, loads):
    """Reduce every measured and within-span point exactly once, under the task load vertices."""
    if isinstance(grid, BracketIGA):
        n = grid.probe_count
        base = (n, n, 3, 3) * 2
        paths = grid.span_paths(fillets(bracket_physical(x)), count)
        if tuple(paths) != BRACKET_REGIONS:
            raise ArithmeticError("The bracket recovery paths no longer match the physical regions.")
        extra = tuple(map(len, paths.values()))
        combined = loads @ response.recovered_stress
        stress = von_mises(combined.reshape(*combined.shape[:-1], -1, 3))
    else:
        s, a = grid.straight_count, grid.corner_count
        seam = len(SEAM_OFFSETS)
        base = s, a, s, seam, seam
        parameters = grid.geometry.physical(x)
        rx, ry = parameters[:2]
        cuts = grid.geometry.arc_intervals(parameters, grid.x.edges, grid.y.edges)
        nx = np.count_nonzero((grid.x.edges > 0.) & (grid.x.edges < OPEN_X - rx)) + 1
        ny = np.count_nonzero((grid.y.edges > 0.) & (grid.y.edges < OPEN_Y - ry)) + 1
        extra = nx * count, (len(cuts) - 1) * count, ny * count, 0, 0
        stress = np.abs(loads @ response.recovered_stress)
    if stress.shape[-1] != sum(base) + sum(extra):
        raise ArithmeticError("The recovered stress has an unexpected physical path layout.")
    site = [stress[..., a].max(axis=(-2, -1)) for a in region_slices(base)]
    within = stress[..., sum(base):]
    for i, a in enumerate(region_slices(extra)):
        if a.stop > a.start:
            site[i] = np.maximum(site[i], within[..., a].max(axis=(-2, -1)))
    return np.stack(site, axis=-1)
