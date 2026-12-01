"""Paired coarse/fine stress archive with geometry-only selection of fine solves."""

import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np

from ..iga_hatch_opt.bm1 import BM1
from ..iga_hatch_opt import geometry as hatch, flexible_geometry as flexible
from .bracket_iga import BracketIGA, von_mises


# Search fine levels and independently held-back verification levels, respectively.
LEVELS = {"bracket": (18., 14.), "hatch": (26., 20.), "hatch_flex": (26., 20.)}
DENSE_BRACKET, DENSE_HATCH = 81, (401, 121)


def load_archive(path):
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file.files}


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def solver(case, archive, spacing, dense=False):
    if case == "bracket":
        return BracketIGA(spacing, DENSE_BRACKET if dense else int(archive["probe_count"]))
    if case in ("hatch", "hatch_flex"):
        counts = DENSE_HATCH if dense else (int(archive["corner_count"]), int(archive["straight_count"]))
        return BM1(spacing, *counts, geometry=flexible if case == "hatch_flex" else hatch)
    raise ValueError(f"Unknown benchmark {case}.")


def evaluate(model, x, *, tangents=False, dense_recovery=False, span_points=None):
    bracket = isinstance(model, BracketIGA)
    options = {"sensitivities": True} if tangents else {}
    if dense_recovery:
        options.update({"recovery_count": DENSE_BRACKET} if bracket else {"recovery_counts": DENSE_HATCH})
    if span_points is not None:
        options["span_points"] = span_points
    response = model.evaluate(x, **options)
    equilibrium = response.reaction_error if bracket else response.force_error
    if not np.isfinite(response.stress).all() or response.residual > 1.0e-8 or equilibrium > 3.0e-6:
        raise ArithmeticError(f"Invalid IGA response for geometry {np.asarray(x).tolist()}.")
    if tangents and (response.jacobian is None or not np.isfinite(response.jacobian).all()):
        raise ArithmeticError(f"Invalid IGA stress derivative for geometry {np.asarray(x).tolist()}.")
    if (dense_recovery or span_points is not None) and (
            response.recovered_stress is None or not np.isfinite(response.recovered_stress).all()):
        raise ArithmeticError(f"Invalid dense recovery for geometry {np.asarray(x).tolist()}.")
    return response, equilibrium


def envelope_peaks(loads, field, *, is_bracket=False):
    combined = loads @ field
    if is_bracket:
        return von_mises(combined.reshape(*combined.shape[:-1], -1, 3)).max(axis=(-2, -1))
    return np.abs(combined).max(axis=(-2, -1))


def hatch_envelope_peaks(loads, field):
    return envelope_peaks(loads, field)


def maximin(x, count):
    """Start nearest the design centre and spread subsequent fine samples geometrically."""
    if not 1 <= count <= len(x):
        raise ValueError("The number of requested samples must fit the geometry block.")
    i = int(np.argmin(np.sum(x**2, axis=1)))
    rows = [i]
    separation = np.sum((x - x[i])**2, axis=1)
    for _ in range(count - 1):
        separation[rows] = -np.inf
        i = int(np.argmax(separation))
        rows.append(i)
        separation = np.minimum(separation, np.sum((x - x[i])**2, axis=1))
    return np.asarray(rows)


def constraint_balanced_rows(benchmark, x, count):
    """Reserve fine labels across strict, loose-only and exterior geometries."""
    tasks = sorted(benchmark.tasks, key=lambda t: t.limit, reverse=not benchmark.is_bracket)
    strict = np.array([benchmark.margin(p, tasks[0]) >= 0. for p in x])
    loose = np.array([benchmark.margin(p, tasks[-1]) >= 0. for p in x])
    strata = (np.flatnonzero(strict), np.flatnonzero(loose & ~strict), np.flatnonzero(~loose))
    first, second = int(.4 * count), int(.3 * count)
    selected = []
    for quota, group in zip((first, second, count - first - second), strata, strict=True):
        n = min(quota, len(group))
        if n:
            selected.extend(group[maximin(x[group], n)])
    if len(selected) < count:
        available = np.setdiff1d(np.arange(len(x)), selected)
        selected.extend(available[maximin(x[available], count - len(selected))])
    return np.asarray(selected, dtype=int)


def build(case, source, destination, count, test_count, *, balance_constraints=False):
    archive = load_archive(source)
    x = archive["x"]
    split = int(archive["train_size"])
    if balance_constraints:
        from .benchmark import Benchmark

        train_rows = constraint_balanced_rows(Benchmark(case, archive), x[:split], count)
    else:
        train_rows = maximin(x[:split], count)
    test_rows = split + maximin(x[split:], test_count)
    rows = np.r_[train_rows, test_rows]
    fine, _ = LEVELS[case]
    model = solver(case, archive, fine)
    stress, elapsed, balance = [], [], []
    span_points = int(archive["span_points"]) if "span_points" in archive else None
    span_peaks = []
    t0 = perf_counter()
    for i, row in enumerate(rows, 1):
        f, error = evaluate(model, x[row], span_points=span_points)
        if f.stress.shape != archive["stress"][row].shape:
            raise ValueError("Fine and coarse archives have different physical observation layouts.")
        stress.append(f.stress)
        elapsed.append(f.seconds)
        balance.append(error)
        if span_points is not None:
            span_peaks.append(envelope_peaks(archive["span_loads"], f.recovered_stress, is_bracket=case == "bracket"))
        print(f"{case} at {fine:g} mm, {i}/{len(rows)}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    extra = {} if span_points is None else {
        "span_points": span_points, "span_loads": archive["span_loads"],
        "coarse_span_peak": archive["span_peak"][rows],
        "fine_span_peak": np.asarray(span_peaks),
    }
    with tmp.open("wb") as file:
        np.savez_compressed(file, case=case, source_hash=digest(source), coarse_spacing=archive["spacing"],
                            fine_spacing=fine, rows=rows, train_size=count, x=x[rows], coarse=archive["stress"][rows],
                            placement="constraint_balanced" if balance_constraints else "global_maximin",
                            fine=stress, per_shape_seconds=elapsed, balance=balance, generation_seconds=perf_counter() - t0,
                            **extra)
    tmp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(LEVELS), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-fine", type=int, default=20)
    parser.add_argument("--test-fine", type=int, default=8)
    parser.add_argument("--balance-constraints", action="store_true",
                        help="Reserve matched fine observations inside both geometric limits.")
    args = parser.parse_args()
    build(args.case, args.archive, args.output, args.train_fine, args.test_fine,
          balance_constraints=args.balance_constraints)


if __name__ == "__main__":
    main()
