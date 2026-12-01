"""Derive manuscript common-start reductions from recorded independent IGA values."""

import ast
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "core_regional_controls"
START_FILE = ROOT / "data" / "common_independent_starts" / "starts.json"
WANTED = {"hatch_flex": (10., 5.96), "bracket": (7., 45.39)}
METHOD = "neural_regional_promotion_pool"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def need(condition, context):
    if not condition:
        raise ValueError(context)


def peak(value):
    stress = float(value)
    need(isfinite(stress) and stress >= 0., "Stress must be finite and nonnegative.")
    return stress


def main():
    starts, setup = read(START_FILE), read(STUDY / "protocol.json")
    seeds = setup["seed_order"]
    need(seeds == [9349, 9479, 9733], "Unexpected original campaign seeds.")
    cases, samples = starts["cases"], starts["rows"]
    need(set(cases) == set(WANTED), "Unexpected common-start case list.")
    records = {}
    for row in samples:
        case, task = row["case"], row["task"]
        grid = WANTED[case][0]
        need((case, task) not in records and row["grid_mm"] == grid
             and 0. <= row["relative_equilibrium_error"] <= 3.e-6,
             f"Invalid independent common-start row: {case}/{task}")
        trace_path = STUDY / f"{case}_{seeds[0]}" / "search.json"
        need(sha(trace_path) == row["campaign_trace_sha256"], f"Original start trace does not match: {case}")
        records[case, task] = tuple(row["x"]), peak(row["peak_mpa"])
    need(len(records) == 12, "Expected one common start for each of the twelve original tasks.")
    reductions = {}
    for case, (grid, rounded) in WANTED.items():
        case_info = cases[case]
        by_task = {task: row for (label, task), row in records.items() if label == case}
        need(len(by_task) == 6 and case_info["independent_grid_mm"] == grid
             and case_info["archive_sha256"] == setup["data_sha256"][case]["archive"]
             and len({r[0] for r in by_task.values()}) == case_info["distinct_feasible_starts"],
             f"Common start metadata does not match core study: {case}")
        per_seed = defaultdict(list)
        for seed in seeds:
            folder = STUDY / f"{case}_{seed}"
            trace = read(folder / "search.json")
            need(trace["case"] == case and trace["seed"] == seed, "Search identity mismatch.")
            expected = {}
            for task in trace["tasks"]:
                name = task["name"]
                x, _ = by_task[name]
                candidates = [arm for arm in task["methods"] if arm["method"] == METHOD]
                need(len(candidates) == 1 and all(tuple(arm["reference_start"]["shape"]["normalized"]) == x
                                                  for arm in task["methods"]),
                     f"Search arms do not use the documented common shape: {case}/{seed}/{name}")
                expected[name] = tuple(candidates[0]["delivered"]["shape"]["normalized"])
            need(set(expected) == set(by_task), "The common-start file must cover all frozen tasks.")
            seen = set()
            with (folder / "independent.csv").open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if row["method"] != METHOD or float(row["grid_mm"]) != grid:
                        continue
                    name = row["task"]
                    need(name not in seen and row["case"] == case and int(row["seed"]) == seed
                         and ast.literal_eval(row["normalized"]) == expected[name]
                         and 0. <= float(row["relative_equilibrium_error"]) <= 3.e-6,
                         f"Returned geometry or record identity differs: {case}/{seed}/{name}")
                    seen.add(name)
                    per_seed[seed].append(by_task[name][1] - peak(row["peak_mpa"]))
            need(seen == set(expected), f"Incomplete same-grid returned stresses: {case}/{seed}")
        values = [v for group in per_seed.values() for v in group]
        value = median(values)
        need(len(values) == 18 and round(value, 2) == rounded, f"Manuscript median does not replay: {case}")
        reductions[case] = {"grid_mm": grid, "paired_conditions": len(values), "retained_lower_stress": sum(v > 0 for v in values),
                            "median_start_minus_returned_peak_MPa": value,
                            "manuscript_median_MPa": round(value, 2),
                            "seed_medians_MPa": {seed: median(v) for seed, v in per_seed.items()}}
    print(json.dumps({"common_start_rows": len(records), "case_results": reductions}, indent=2))


if __name__ == "__main__":
    main()
