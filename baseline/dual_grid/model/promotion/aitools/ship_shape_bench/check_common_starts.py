"""Compute independent-grid feasible-start stresses for the two benchmark studies."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .benchmark import Benchmark
from .fixed_load_search import write_json
from .multifidelity_data import evaluate, load_archive, solver
from .signed_transfer_screen import digest
from .target_data import TARGET_POINTS


CASES = {"hatch_flex": ("flex_hatch_20261129", 10.), "bracket": ("bracket_span_20261129", 7.)}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((a.campaign/"protocol.json").read_text(encoding="utf-8"))
    checks, archives = [], {}
    for case, (series, grid) in CASES.items():
        file = a.data/series/"archives"/f"{case}_coarse_archive.npz"
        source = load_archive(file)
        archives[case] = {"archive_sha256": digest(file), "independent_grid_mm": grid}
        if archives[case]["archive_sha256"] != protocol["data_sha256"][case]["archive"]:
            raise ValueError("The common start archive and test protocol differ.")
        benchmark = Benchmark(case, source)
        trace = a.campaign/f"{case}_{protocol['seed_order'][0]}"/"search.json"
        mesh = solver(case, source, grid, dense=True)
        cache = {}
        for task in json.loads(trace.read_text(encoding="utf-8"))["tasks"]:
            validated = next(t for t in benchmark.tasks if t.name == task["name"])
            if not np.array_equal(np.asarray(validated.loads), np.asarray(task["loads"])):
                raise ValueError("The benchmark start and actual campaign load compositions differ.")
            x = tuple(benchmark.feasible_start(validated))
            if any(tuple(row["reference_start"]["shape"]["normalized"]) != x for row in task["methods"]):
                raise ValueError("The test arm used a different normalized start contour.")
            if x not in cache:
                cache[x] = evaluate(mesh, x, span_points=TARGET_POINTS)
            response, equilibrium = cache[x]
            if not 0. <= equilibrium <= 3.e-6:
                raise ValueError("An independent common start did not pass force balance.")
            peak = float(benchmark.objective(response.recovered_stress, validated))
            checks.append({"case": case, "task": task["name"], "grid_mm": grid, "x": x,
                           "relative_equilibrium_error": equilibrium, "peak_mpa": peak,
                           "campaign_trace_sha256": digest(trace)})
            print(case, task["name"], peak, flush=True)
        archives[case]["distinct_feasible_starts"] = len(cache)
    write_json(a.output/"starts.json", {"cases": archives, "rows": checks,
                                        "accounting": "Post-search independent verification, outside all online budgets."})


if __name__ == "__main__":
    main()
