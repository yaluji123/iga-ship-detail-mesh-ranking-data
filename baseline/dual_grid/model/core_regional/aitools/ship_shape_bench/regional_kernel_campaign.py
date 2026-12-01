"""Run and independently score the paired regional search comparisons."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from .benchmark import Benchmark
from .multifidelity import INTERLEAVED
from .multifidelity_data import evaluate, load_archive, solver
from .neural_shape import KERNEL_FULL, KERNEL_SHARED_COARSE, REGIONAL_POOL, run

CASES = {
    "hatch_flex": ("flex_hatch_20261129", "light_clearance", (10.0,)),
    "bracket": ("bracket_span_20261129", "light_mass_0.95", (8.0, 7.0)),
}
METHODS = (REGIONAL_POOL, KERNEL_SHARED_COARSE, KERNEL_FULL)
NEW_SEEDS = (9349, 9479, 9733)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "new_seeds"), required=True)
    parser.add_argument("--reuse-search", type=Path,
                        help="Recover already frozen decisions from a compatible campaign interrupted before assessment.")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = args.data.resolve()
    configs = {}
    for case, (folder, _, _) in CASES.items():
        paths = {
            "archive": data / folder / "archives" / f"{case}_coarse_archive.npz",
            "paired": data / folder / "archives" / f"{case}_fine_archive.npz",
            "target_archive": data / "support_search_20261130/diverse_labels" / f"{case}_decision_target.npz",
            "exclude_target_archive": data / "target_ranking_20261129/archives" / f"{case}_decision_target.npz",
            "regional_labels": data / "regional_search_20261130" / f"{case}_separated_regions.npz",
        }
        configs[case] = paths
    seeds = (8581,) if args.phase == "pilot" else NEW_SEEDS
    protocol = {
        "phase": args.phase, "seed_order": seeds, "method_order": METHODS,
        "tasks": {c: CASES[c][1] if args.phase == "pilot" else "all six preregistered constraints and load envelopes"
                  for c in CASES},
        "independent_grids_mm": {c: CASES[c][2] for c in CASES},
        "solve_order": INTERLEAVED, "independent_points_per_span": 33,
        "data_sha256": {case: {k: digest(v) for k, v in paths.items()}
                        for case, paths in configs.items()},
        "source_sha256": {p.name: digest(p) for p in
                          (Path(__file__).with_name(n) for n in
                           ("regional_kernel_campaign.py", "neural_shape.py", "regional_verification.py",
                            "kernel_regional.py", "kernel_coarse.py"))},
        "evaluation": "Returned independent native peak in MPa, after freezing all decisions within each case and seed. Pair within each task. Aggregate by seed groups.",
    }
    if args.reuse_search is not None:
        previous = json.loads((args.reuse_search / "protocol.json").read_text(encoding="utf-8"))
        for key in ("phase", "seed_order", "method_order", "tasks", "solve_order", "data_sha256"):
            if json.dumps(previous[key]) != json.dumps(protocol[key]):
                raise ValueError("Frozen search uses a different " + key)
        for name, value in protocol["source_sha256"].items():
            if name != Path(__file__).name and value != previous["source_sha256"][name]:
                raise ValueError("Frozen search uses different " + name)
        protocol["reused_decisions_sha256"] = {
            p.parent.name: digest(p) for p in sorted(args.reuse_search.glob("*/search.json"))
        }
    write_json(out / "protocol.json", protocol)
    for seed in seeds:
        for case, (_, pilot_task, grids) in CASES.items():
            paths = configs[case]
            case_out = out / f"{case}_{seed}"
            case_out.mkdir()
            cmd = parser_namespace(case, seed, paths, case_out / "search.json",
                                   [pilot_task] if args.phase == "pilot" else None)
            if args.reuse_search and case_out.name in protocol["reused_decisions_sha256"]:
                copyfile(args.reuse_search / case_out.name / "search.json", cmd.output)
                assert digest(cmd.output) == protocol["reused_decisions_sha256"][case_out.name]
            else:
                run(cmd)
            search = json.loads(cmd.output.read_text(encoding="utf-8"))
            archive = load_archive(paths["archive"])
            benchmark = Benchmark(case, archive)
            tasks = {t.name: t for t in benchmark.tasks}
            lookup = {tuple(np.round(x, 10)) for bank in (archive, load_archive(paths["paired"]),
                                                       load_archive(paths["target_archive"]),
                                                       load_archive(paths["exclude_target_archive"]))
                      for x in bank["x"]}
            solvers = {grid: solver(case, archive, grid, dense=True) for grid in grids}
            cache = {}
            checks = []
            for record in search["tasks"]:
                task = tasks[record["name"]]
                assert [row["method"] for row in record["methods"]] == list(METHODS)
                assert all(row["reference_start"] == record["methods"][0]["reference_start"]
                           for row in record["methods"])
                for row in record["methods"]:
                    assert row["calls"] == {"C": 6, "F": 4}
                    assert row["verification_calls"] == {"shared_start": 1, "finalist": 1}
                    assert [e["level"] for e in row["events"]] == list(INTERLEAVED)
                    assert all(tuple(np.round(e["normalized"], 10)) not in lookup for e in row["events"]
                               if e["level"] == "C" and e["selection"]["kind"] != "shared_start")
                    x = tuple(row["delivered"]["shape"]["normalized"])
                    assert benchmark.margin(x, task) >= -1.e-8
                    for grid, model in solvers.items():
                        t0 = perf_counter()
                        key = (grid, x)
                        if key not in cache:
                            cache[key] = evaluate(model, x, span_points=33)
                        response, equilibrium = cache[key]
                        assert np.isfinite(equilibrium) and equilibrium < 1.e-5
                        checks.append({
                            "case": case, "seed": seed, "task": task.name, "method": row["method"],
                            "grid_mm": grid, "peak_mpa": float(benchmark.objective(response.recovered_stress, task)),
                            "geometry_ratio": benchmark.geometry_ratio(x), "relative_equilibrium_error": equilibrium,
                            "seconds": perf_counter() - t0, "normalized": x,
                        })
                    print(case, seed, task.name, row["method"], [(p["grid_mm"], round(p["peak_mpa"], 3))
                                                                 for p in checks[-len(grids):]], flush=True)
            with (case_out / "independent.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
                writer.writeheader()
                writer.writerows(checks)


def parser_namespace(case, seed, paths, output, task):
    from argparse import Namespace
    return Namespace(case=case, seed=seed, training_seed=None, task=task, output=output,
                     method=list(METHODS), **paths, reserve_coarse_best=True, dense_final_recovery=False,
                     calibrate_promotion=False, warm_coarse_from_archive=True, warm_kriging_from_archive=False,
                     profile_verification=None, paired_verification=None, regional_promotion_lookahead=False,
                     competitive_verification_reference=False)


if __name__ == "__main__":
    main()
