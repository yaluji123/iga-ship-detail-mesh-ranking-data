"""Repeat one archived, equal-budget optimization task with live IGA solves."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


MODEL = Path(__file__).resolve().parent
DATA = MODEL.parent / "data"
REGIONAL = "neural_regional_promotion_pool"
KRIGING = "kriging_target"
CASES = {
    "bracket": ("bracket_span_20261129", "light_mass_0.95", 7.0),
    "hatch_flex": ("flex_hatch_20261129", "light_clearance", 10.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--seed", type=int, choices=[8581, 8737, 8923], default=8581)
    parser.add_argument("--task", help="One named load envelope and geometry constraint.")
    parser.add_argument("--arm", choices=["base", "profile"], default="base",
                        help="base compares the regional model and conditioned Kriging; profile fits the profile extension.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path for the full search trace.")
    args = parser.parse_args()
    case = args.case
    group, default_task, spacing = CASES[case]
    task_name = args.task or default_task
    output = args.output.resolve()
    mesh_report = output.with_name(output.stem + "_independent.json")
    if output == mesh_report or output.exists() or mesh_report.exists():
        parser.error("Choose a new output file and independent assessment file.")

    # Fix the numerical libraries' thread counts before importing NumPy or PyTorch.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    coarse = DATA / group / "archives" / f"{case}_coarse_archive.npz"
    fine = coarse.with_name(f"{case}_fine_archive.npz")
    target = DATA / "support_search_20261130" / "diverse_labels" / f"{case}_decision_target.npz"
    excluded = DATA / "target_ranking_20261129" / "archives" / target.name
    labels = DATA / "regional_search_20261130" / f"{case}_separated_regions.npz"
    study = DATA / "profile_transfer_20261130"
    cmd = [
        sys.executable, "-B", "-m", "aitools.ship_shape_bench.neural_shape",
        "--case", case, "--archive", str(coarse), "--paired", str(fine),
        "--target-archive", str(target), "--exclude-target-archive", str(excluded),
        "--regional-labels", str(labels), "--seed", str(args.seed), "--task", task_name,
        "--reserve-coarse-best", "--warm-coarse-from-archive", "--output", str(output),
    ]
    if args.arm == "base":
        cmd.extend(["--warm-kriging-from-archive", "--method", REGIONAL, KRIGING])
    else:
        cmd.extend(["--profile-verification", str(study / f"{case}_profiles.npz"), "--method", REGIONAL])
    subprocess.run(cmd, cwd=MODEL, check=True)

    # Resolve the bundled model when Python is run in isolated mode.
    sys.path.insert(0, str(MODEL))
    from aitools.ship_shape_bench.benchmark import Benchmark
    from aitools.ship_shape_bench.multifidelity_data import evaluate, load_archive, solver

    trace = json.loads(output.read_text(encoding="utf-8"))
    archive = load_archive(coarse)
    benchmark = Benchmark(case, archive)
    task = next(t for t in benchmark.tasks if t.name == task_name)
    mesh = solver(case, archive, spacing, dense=True)
    if case == "bracket":
        rows = json.loads((study / f"bracket_7mm_{args.seed}.json").read_text(encoding="utf-8"))["rows"]
        reference = {name: row["V"] for name, row in next(r for r in rows if r["task"] == task_name)["methods"].items()}
    else:
        with (study / "endpoints.csv").open(encoding="utf-8-sig", newline="") as stream:
            reference = {r["method"]: float(r["T"]) for r in csv.DictReader(stream)
                         if r["case"] == case and r["task"] == task_name and int(r["seed"]) == args.seed}

    checked = []
    for row in trace["tasks"][0]["methods"]:
        shape = tuple(row["delivered"]["shape"]["normalized"])
        if row["calls"] != {"C": 6, "F": 4} or benchmark.margin(shape, task) < -1.0e-8:
            raise ValueError("The solver-call budget or returned shape constraint failed.")
        response, equilibrium = evaluate(mesh, shape, span_points=33)
        peak = float(benchmark.objective(response.recovered_stress, task))
        expected = reference[f"{args.arm}_{row['method']}"]
        checked.append({"method": row["method"], "normalized_shape": shape,
                        "search_verification_peak_mpa": row["delivered"]["peak_mpa"],
                        "independent_peak_mpa": peak, "archived_independent_peak_mpa": expected,
                        "difference_mpa": peak - expected, "relative_equilibrium_error": float(equilibrium)})
    report = {"case": case, "seed": args.seed, "task": task.name, "independent_spacing_mm": spacing,
              "points_per_span": 33, "methods": checked}
    mesh_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
