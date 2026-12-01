"""Run matched regional bracket searches under two fixed load compositions."""

import argparse
import csv
from dataclasses import asdict
from inspect import getsourcefile
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
import torch

from ..iga_shape_opt.paired import matern
from . import bracket_geometry
from .benchmark import Benchmark, DesignTask
from .kernel_coarse import _matern52
from .kernel_regional import KernelRegionalRanking
from .multifidelity import INTERLEAVED
from .multifidelity_data import digest, evaluate, load_archive, solver
from .neural_field import tensor, train_fields
from .neural_shape import KERNEL_FULL, KERNEL_SHARED_COARSE, REGIONAL_POOL, fit_kriging, learned_search
from .regional_verification import RegionalRanking, check_regional_archive, signed_peaks
from .search import design_pool
from .span_surrogate import SpanGoal
from .stress_regions import BRACKET_REGIONS, probe_sizes, region_slices
from .target_data import TARGET_POINTS, read_target


SCHEMA = "bracket-fixed-load-standard-search-dense-verification-v1"
COMPOSITIONS = ((1., 1.), (1., .5))
GRIDS = {"C": 72., "F": 18., "R": 9.}
CHECK_GRIDS = (8., 7.)
METHODS = (REGIONAL_POOL, KERNEL_SHARED_COARSE, KERNEL_FULL)
SOURCES = {
    "coarse": "bracket_span_20261129/archives/bracket_coarse_archive.npz",
    "paired": "bracket_span_20261129/archives/bracket_fine_archive.npz",
    "verification": "support_search_20261130/diverse_labels/bracket_decision_target.npz",
    "regions": "regional_search_20261130/bracket_separated_regions.npz",
    "old_verification": "target_ranking_20261129/archives/bracket_decision_target.npz",
}
GAP_LENGTH = .50


def write_json(path, document):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, allow_nan=False)
        handle.write("\n")


def geometry_key(value):
    return tuple(np.round(value, 10))


def validate_fixed_archive(coarse, paired, target, original, labels):
    sizes = probe_sizes("bracket", coarse)
    x = labels["x"]
    if (x.shape != (44, 4) or not np.array_equal(x, target["x"])
            or not np.array_equal(labels["row"], np.arange(len(x))) or not np.isfinite(x).all()):
        raise ValueError("Fixed-load target geometries must match the 44 original rows in order.")
    if (float(coarse["spacing"]) != GRIDS["C"] or float(paired["fine_spacing"]) != GRIDS["F"]
            or not np.array_equal(labels["grids_mm"], list(GRIDS.values()))
            or tuple(labels["names"]) != BRACKET_REGIONS
            or int(labels["target_points"]) != TARGET_POINTS
            or int(labels["n_standard_probes"]) != sum(sizes)
            or not np.array_equal(labels["loads"], np.asarray(COMPOSITIONS)[:, None, :])):
        raise ValueError("The fixed-load archive uses unexpected loads, grids, or probe support.")
    mass = labels["mass_ratio"]
    nominal_mass = bracket_geometry.bracket_mass(bracket_geometry.NOMINAL)
    recomputed = [bracket_geometry.bracket_mass(bracket_geometry.physical(row)) / nominal_mass for row in x]
    if mass.shape != (44,) or not np.allclose(mass, recomputed, atol=1.e-10, rtol=0.):
        raise ValueError("The fixed-load archive mass ratios fail geometry replay.")
    peak_shape = (len(x), len(COMPOSITIONS), len(sizes))
    target_peaks = labels["target_region_MPa"]
    if (target_peaks.shape != peak_shape or not np.isfinite(target_peaks).all() or np.any(target_peaks < 0.)
            or not np.array_equal(target_peaks.max(axis=-1), labels["target_peak"])):
        raise ValueError("Invalid native regional verification labels.")
    for level in ("coarse", "fine"):
        field_key = f"{level}_signed_standard_MPa"
        field = labels[field_key]
        if field.shape != (len(x), 2, 3 * sum(sizes)) or not np.array_equal(field, original[field_key]):
            raise ValueError(f"Fixed-load {level} signed fields differ from the original fields.")
        combined = np.einsum("tlk,nkp->ntlp", labels["loads"], field)
        recomputed = signed_peaks(tensor(combined), region_slices(sizes), bracket=True).numpy()
        stored = labels[f"{level}_standard_region_MPa"]
        if stored.shape != peak_shape or not np.allclose(stored, recomputed, atol=1.e-8, rtol=0.):
            raise ValueError(f"Fixed-load {level} regional peaks do not recover from signed fields.")


def read_inputs(data_root, fixed_archive, extra_exclusions):
    paths = {key: data_root / path for key, path in SOURCES.items()}
    manifest_path = fixed_archive.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {key: digest(path) for key, path in paths.items()}
    hashes.update(fixed_archive=digest(fixed_archive), fixed_manifest=digest(manifest_path))
    reports = {"source_sha256": "coarse", "paired_sha256": "paired",
               "source_target_sha256": "verification", "source_regional_sha256": "regions"}
    labels = load_archive(fixed_archive)
    if (manifest["schema"] != SCHEMA or str(labels["schema"]) != SCHEMA
            or manifest["sha256"] != hashes["fixed_archive"]
            or any(str(labels[key]) != hashes[source]
                   or manifest["source_files"][SOURCES[source]] != hashes[source]
                   for key, source in reports.items())):
        raise ValueError("Fixed-load archive lineage differs from the supplied training files and manifest.")
    coarse = load_archive(paths["coarse"])
    paired = load_archive(paths["paired"])
    if str(paired["source_hash"]) != hashes["coarse"] or str(paired["case"]) != "bracket":
        raise ValueError("The bracket paired archive does not match the coarse input.")
    paired_rows = paired["rows"]
    if not np.array_equal(coarse["x"][paired_rows], paired["x"]):
        raise ValueError("Paired shape coordinates differ from the referenced coarse rows.")
    target, old = (read_target(paths[key], "bracket", paths["coarse"], paths["paired"], paired)
                   for key in ("verification", "old_verification"))
    original = load_archive(paths["regions"])
    check_regional_archive(original, "bracket", coarse, target, {
        "source_sha256": hashes["coarse"], "paired_sha256": hashes["paired"],
        "verification_sha256": hashes["verification"],
    })
    validate_fixed_archive(coarse, paired, target, original, labels)
    excluded = {geometry_key(row) for bank in (coarse, paired, target, old) for row in bank["x"]}
    hashes["extra_exclusion_files"] = {}
    for path in extra_exclusions:
        values = np.atleast_2d(load_archive(path)["x"])
        if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
            raise ValueError(f"Exclusion file must contain finite four-dimensional coordinates: {path}")
        excluded.update(map(geometry_key, values))
        hashes["extra_exclusion_files"][str(path)] = digest(path)
    return coarse, paired, labels, tuple(sorted(excluded)), hashes


def gap_interpolator(history, column):
    x = np.asarray(list(history))
    y = np.asarray(list(history.values()))[:, column]
    centre = float(y.mean())
    covariance = matern(cdist(x, x), GAP_LENGTH) + 1.e-6 * np.eye(len(x))
    coefficients = tensor(cho_solve(cho_factor(covariance, lower=True), y - centre))
    sites = tensor(x)

    def predict(points, measured=False):
        if measured:
            return tensor(np.asarray([history[tuple(row)][column] for row in points.detach().numpy()]))
        return (centre + _matern52(points, sites, GAP_LENGTH) @ coefficients).clamp_min(0.)

    return predict


class FixedLoadSpanGoal(SpanGoal):
    """Use live dense recovery for the load-specific C/F objectives and reserve gate."""

    def __init__(self, loads):
        self.loads = loads
        self.points = TARGET_POINTS
        self.is_bracket = True

    def condition(self, coarse, fine, column):
        coarse_gap = gap_interpolator(coarse, column)
        fine_gap = gap_interpolator(fine, column)

        def predict(x, measured, *, with_coarse=False):
            f = fine_gap(x, measured=measured)
            return (f, coarse_gap(x, measured=measured)) if with_coarse else f

        return predict


def freeze_task_search(benchmark, task, fields, solvers, rankers, span, excluded, seed, search, pool_factory, methods):
    pool = pool_factory(benchmark, task, seed, 8)
    reference_cache = {}
    rows = [search(benchmark, task, fields, solvers, pool, reference_cache, seed, method,
                   span_goal=span, reserve_coarse_best=True,
                   regional_ranking=rankers.get(method, rankers[REGIONAL_POOL]),
                   compare_target=True, excluded_geometries=excluded) for method in methods]
    start = geometry_key(benchmark.feasible_start(task))
    banned = set(excluded)
    for row, method in zip(rows, methods, strict=True):
        if (row["method"] != method or row["calls"] != {"C": 6, "F": 4}
                or row["verification_calls"] != {"shared_start": 1, "finalist": 1}
                or "".join(e["level"] for e in row["events"]) != INTERLEAVED
                or row["reference_start"] != rows[0]["reference_start"]):
            raise ValueError(f"Incorrect search schedule or shared start for {task.name} {method}.")
        coarse = {geometry_key(e["normalized"]) for e in row["events"] if e["level"] == "C"}
        fine = {geometry_key(e["normalized"]) for e in row["events"] if e["level"] == "F"}
        finalist = geometry_key(row["reference_frozen"]["shape"]["normalized"])
        delivered = row["delivered"]["shape"]["normalized"]
        if (len(coarse) != 6 or len(fine) != 4 or not fine <= coarse or start not in fine
                or bool((coarse - {start}) & banned) or finalist not in (fine - {start})
                or benchmark.margin(delivered, task) < -1.e-8):
            raise ValueError(f"Invalid geometry or held-out exclusion for {task.name} {method}.")
        print(seed, task.name, method, "R", row["delivered"]["peak_mpa"], flush=True)
    return {**asdict(task), "distinct_verification_solves": len(reference_cache), "methods": rows}


def independent_checks(path, benchmark, archive, seed, frozen, decision_hash):
    if digest(frozen) != decision_hash:
        raise ValueError("Independent meshes require the exact frozen decisions.")
    tasks = {task.name: task for task in benchmark.tasks}
    search = json.loads(frozen.read_text(encoding="utf-8"))
    meshes = {spacing: solver("bracket", archive, spacing, dense=True) for spacing in CHECK_GRIDS}
    cache = {}
    scored = []
    for record in search["tasks"]:
        task = tasks[record["name"]]
        for row in record["methods"]:
            x = tuple(row["delivered"]["shape"]["normalized"])
            for spacing, model in meshes.items():
                key = (spacing, x)
                if key not in cache:
                    cache[key] = evaluate(model, x, span_points=TARGET_POINTS)
                response, equilibrium = cache[key]
                scored.append({"seed": seed, "task": task.name, "method": row["method"], "grid_mm": spacing,
                               "peak_mpa": float(benchmark.objective(response.recovered_stress, task)),
                               "geometry_ratio": float(benchmark.geometry_ratio(x)),
                               "relative_equilibrium_error": float(equilibrium),
                               "reference_accepted": row["reference_accepted"], "normalized": x})
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)


def run_fixed_load(data_root, fixed_archive, output, *, seeds, limits=(.95,), benchmark_factory=Benchmark,
                   search=learned_search, pool_factory=design_pool, protocol_only=False, extra_exclusions=(),
                   methods=METHODS, extra_sources=(), extra_inputs=None, ranker_aliases=None,
                   study=None):
    """Freeze search records before independent checks; custom methods use the neural regional ranker."""
    seeds, limits = tuple(seeds), tuple(limits)
    methods = tuple(methods)
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Specify at least one distinct nonnegative seed.")
    if not limits or len(set(limits)) != len(limits) or any(not np.isfinite(limit) or limit <= 0 for limit in limits):
        raise ValueError("Specify distinct positive mass ratios.")
    if not methods or len(set(methods)) != len(methods) or (search is learned_search and set(methods) - set(METHODS)):
        raise ValueError("Specify distinct method labels and use a custom search for additional methods.")
    aliases = dict(ranker_aliases or {})
    if set(aliases) - set(methods) or set(aliases.values()) - set(METHODS):
        raise ValueError("A ranker alias must bind a study method to a known regional model.")
    required_rankers = {aliases.get(method, method) for method in methods}
    archive, paired, labels, excluded, hashes = read_inputs(data_root, fixed_archive, extra_exclusions)
    inputs = extra_inputs or {}
    if inputs.keys() & hashes.keys():
        raise ValueError("Additional input names cannot override the fixed-load archives.")
    hashes.update({name: digest(path) for name, path in inputs.items()})
    task_list = tuple(DesignTask(f"fixed_{load[0]:g}_{load[1]:g}_mass_{limit:g}", (load,), limit)
                      for load in COMPOSITIONS for limit in limits)
    code = {Path(__file__).with_name(name) for name in
            ("fixed_load_search.py", "neural_shape.py", "regional_verification.py", "kernel_regional.py",
             "kernel_coarse.py", "bracket_geometry.py", "bracket_iga.py", "multifidelity_data.py",
             "multifidelity.py", "neural_field.py", "search.py", "span_surrogate.py", "stress_regions.py")}
    code.update(Path(path).resolve() for path in extra_sources)
    for callback in (benchmark_factory, search, pool_factory):
        source = getsourcefile(callback)
        if source and Path(source).is_file():
            file = Path(source).resolve()
            code.add(file)
            if file.name == "equal_mass_search.py":
                code.add(file.with_name("equal_mass_domain.py"))
    protocol = {
        "seed_order": seeds, "method_order": methods, "tasks": [asdict(task) for task in task_list],
        "search_geometry_interface": f"{benchmark_factory.__module__}.{benchmark_factory.__qualname__}",
        "search_entry": f"{search.__module__}.{getattr(search, '__qualname__', type(search).__qualname__)}",
        "pool_entry": f"{pool_factory.__module__}.{pool_factory.__qualname__}",
        "solve_order": INTERLEAVED, "search_grids_mm": GRIDS, "independent_grids_mm": CHECK_GRIDS,
        "span_points": TARGET_POINTS, "excluded_geometries": len(excluded), "data_sha256": hashes,
        "code_sha256": {path.name: digest(path) for path in sorted(code)},
        "search_support": "C/F signed regular fields condition regional maps. C/F decisions use native within-span peak.",
        "common_reserve_gap": f"Matérn 5/2 length {GAP_LENGTH}, learned only from observed within-span minus regular peaks.",
        "verification": "One common R start and one distinct R finalist per method. Return the start if the finalist fails R.",
        "evaluation": "Freeze all search records before independent native 8 and 7 mm checks of returned shapes.",
        "protocol_only": protocol_only,
    }
    if aliases:
        protocol["base_regional_rankers"] = aliases
    if study:
        protocol["study"] = study
        if "selection_objectives" in study:
            protocol["selection_objectives"] = study["selection_objectives"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    if protocol_only:
        return protocol

    torch.set_num_threads(1)
    benchmark = benchmark_factory("bracket", archive)
    if benchmark.dimension != 4:
        raise ValueError("Training and the IGA solver require four physical shape coordinates.")
    benchmark.tasks = task_list
    span = FixedLoadSpanGoal(labels["loads"])
    solvers = {level: solver("bracket", archive, spacing, dense=level == "R") for level, spacing in GRIDS.items()}
    frozen = {}
    for seed in seeds:
        coarse_model, fine_model, training = train_fields(benchmark, archive, paired, seed)
        fields = (coarse_model, fine_model)
        rankers = {
            REGIONAL_POOL: RegionalRanking(benchmark, "bracket", archive, labels, fine_model.features, warm_coarse=True),
        }
        if KERNEL_SHARED_COARSE in required_rankers:
            rankers[KERNEL_SHARED_COARSE] = KernelRegionalRanking(benchmark, "bracket", archive, labels, warm_coarse=True)
        if KERNEL_FULL in required_rankers:
            kriging = fit_kriging(archive, paired, fields)[0][0]
            rankers[KERNEL_FULL] = KernelRegionalRanking(benchmark, "bracket", archive, labels, warm_coarse=True,
                                                        coarse_kriging=kriging)
        rankers.update({name: rankers[base] for name, base in aliases.items()})
        records = [freeze_task_search(benchmark, task, fields, solvers, rankers, span, excluded, seed, search,
                                      pool_factory, methods)
                   for task in task_list]
        folder = output / str(seed)
        folder.mkdir()
        path = folder / "search.json"
        write_json(path, {"seed": seed, "offline_training": training, "tasks": records,
                          "regional_fit": {name: ranker.records for name, ranker in rankers.items()}})
        frozen[seed] = (path, digest(path))
    write_json(output / "frozen_decisions.json", {str(seed): value for seed, (_, value) in frozen.items()})
    for seed, (path, value) in frozen.items():
        independent_checks(path.parent / "independent.csv", benchmark, archive, seed, path, value)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fixed-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, action="append")
    parser.add_argument("--mass-limit", type=float, action="append", default=None)
    parser.add_argument("--exclude-npz", type=Path, action="append", default=[])
    parser.add_argument("--protocol-only", action="store_true", help="Validate archives and write the frozen protocol only.")
    args = parser.parse_args()
    run_fixed_load(args.data, args.fixed_archive, args.output, seeds=args.seed, limits=args.mass_limit or (.95,),
                   protocol_only=args.protocol_only, extra_exclusions=args.exclude_npz)


if __name__ == "__main__":
    main()
