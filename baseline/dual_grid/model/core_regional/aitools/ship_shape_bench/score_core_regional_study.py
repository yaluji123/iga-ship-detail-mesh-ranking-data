"""Verify the two-structure regional-kernel campaign and report paired geometric outcomes."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from ..iga_hatch_opt.__main__ import TASKS as HATCH_TASKS
from ..iga_hatch_opt import flexible_geometry as hatch
from .benchmark import BRACKET_TASKS
from . import bracket_geometry as bracket
from .score_dual_grid import (ENGINEERING_MPA, EQUILIBRIUM_LIMIT, GATE_TOL_MPA, SCHEDULE, TIE_MPA,
                             coord, direction, effects, file_hash, number, read_json, require)


NEURAL = "neural_regional_promotion_pool"
CONTROLS = ("regional_kernel_shared_coarse", "regional_kernel")
METHODS = (NEURAL, *CONTROLS)
CASE_GRIDS = {"hatch_flex": (10.,), "bracket": (8., 7.)}
REFERENCE = {"hatch_flex": 12., "bracket": 9.}
DIM = {"hatch_flex": 7, "bracket": 4}
ARCHIVE_DIR = {"hatch_flex": "flex_hatch_20261129", "bracket": "bracket_span_20261129"}
HATCH_SPEC = {t.name: (t.minimum_opening, ((1., t.lower_load), (1., t.upper_load))) for t in HATCH_TASKS}
BRACKET_SPEC = {t.name: (t.limit, t.loads) for t in BRACKET_TASKS}
TASKS = {"hatch_flex": HATCH_SPEC, "bracket": BRACKET_SPEC}
NOMINAL = {"hatch_flex": hatch.AREA_NOMINAL, "bracket": bracket.bracket_mass(bracket.NOMINAL)}
GEOMETRY_TOL = 1.e-8


def archive_files(data, case):
    direct = data / ARCHIVE_DIR[case] / "archives"
    return {
        "archive": direct / f"{case}_coarse_archive.npz",
        "paired": direct / f"{case}_fine_archive.npz",
        "target_archive": data / "support_search_20261130/diverse_labels" / f"{case}_decision_target.npz",
        "exclude_target_archive": data / "target_ranking_20261129/archives" / f"{case}_decision_target.npz",
        "regional_labels": data / "regional_search_20261130" / f"{case}_separated_regions.npz",
    }


def key(x):
    return tuple(np.round(x, 10))


def audit_archives(data, protocol):
    excluded = {}
    for case in CASE_GRIDS:
        paths = archive_files(data, case)
        require({name: file_hash(path) for name, path in paths.items()} == protocol["data_sha256"][case],
                f"{case}: input archive SHA-256 mismatch.")
        bank = set()
        for name, path in paths.items():
            if name != "regional_labels":
                with np.load(path, allow_pickle=False) as values:
                    require(values["x"].ndim == 2 and values["x"].shape[1] == DIM[case],
                            f"{case}: incorrect excluded-archive geometry dimension.")
                    bank.update(map(tuple, values["x"]))
        excluded[case] = bank
    return excluded


@lru_cache(maxsize=8_192)
def shape_geometry(case, x):
    if case == "bracket":
        quantity = bracket.bracket_mass(bracket.physical(x))
        convexity = 0.
    else:
        quantity = hatch.opening_area(hatch.physical(x))
        convexity = float(hatch.convexity_margin(x))
    return quantity, quantity / NOMINAL[case], convexity


def geometry_check(case, row, limit, context):
    x = coord(row["normalized"], DIM[case], -1., 1.)
    quantity, ratio, convexity = shape_geometry(case, x)
    margin = limit - ratio if case == "bracket" else min(ratio - limit, convexity)
    require(margin >= -GEOMETRY_TOL, f"{context}: infeasible CAD contour.")
    if "geometry_ratio" in row:
        require(abs(number(row["geometry_ratio"], context) - ratio) <= GEOMETRY_TOL,
                f"{context}: recorded geometry ratio does not match CAD.")
    name = "added_bracket_mass_kg" if case == "bracket" else "area_mm2"
    if name in row:
        require(abs(number(row[name], context) - quantity) <= GEOMETRY_TOL * NOMINAL[case],
                f"{context}: recorded physical geometry quantity does not match CAD.")
    return x, quantity, ratio


def audit_arm(case, limit, arm, excluded, label):
    require(arm["schedule"] == SCHEDULE == "".join(e["level"] for e in arm["events"])
            and arm["calls"] == {"C": 6, "F": 4} and arm["verification_calls"] == {"shared_start": 1, "finalist": 1},
            f"{label}: invalid C/F/R budget.")
    coarse, fine = {}, {}
    solve_seconds = {"C": 0., "F": 0.}
    for event in arm["events"]:
        x, _, _ = geometry_check(case, event, limit, label)
        level = event["level"]
        bank = coarse if level == "C" else fine
        require(x not in bank and (level == "C" or x in coarse), f"{label}: duplicate geometry or premature F solve.")
        if level == "C" and coarse:
            require(key(x) not in excluded, f"{label}: online C search used an archived training shape.")
        require(number(event["equilibrium_error"], label, nonnegative=True) <= EQUILIBRIUM_LIMIT,
                f"{label}: C/F equilibrium tolerance failed.")
        bank[x] = number(event["peak_mpa"], label, nonnegative=True)
        solve_seconds[level] += number(event["iga_seconds"], label, nonnegative=True)
    start, finalist, delivered = (arm[k] for k in ("reference_start", "reference_frozen", "delivered"))
    xs, xf, xd = (geometry_check(case, record["shape"], limit, label)[0] for record in (start, finalist, delivered))
    r0, rf, rd = (number(record["peak_mpa"], label, nonnegative=True) for record in (start, finalist, delivered))
    require(xs == next(iter(coarse)) == next(iter(fine)) and xf in fine and xf != xs,
            f"{label}: invalid shared start or shortlisted finalist.")
    for field, observed in (("fine_min_peak_mpa", min(fine.values())), ("fine_selected_peak_mpa", fine[xf]),
                            ("fine_start_peak_mpa", fine[xs])):
        require(isclose(number(arm[field], label), observed, rel_tol=0., abs_tol=TIE_MPA),
                f"{label}: measured fine peak does not match {field}.")
    accepted = arm["reference_accepted"]
    require(isinstance(accepted, bool) and accepted == (rf <= r0 + GATE_TOL_MPA)
            and delivered == (finalist if accepted else start),
            f"{label}: delivered contour violates the measured R gate.")
    rankings = {}
    for entry in arm["target_recommendation"]:
        x = coord(entry["normalized"], DIM[case], -1., 1.)
        require(x in fine and x != xs and x not in rankings
                and abs(number(entry["fine_peak_mpa"], label) - fine[x]) <= TIE_MPA,
                f"{label}: invalid F/R candidate recommendation.")
        rankings[x] = (number(entry["expected_verified_improvement_mpa"], label),
                       number(entry["target_mean_mpa"], label))
    require(rankings.keys() == (fine.keys() - {xs}), f"{label}: incomplete finalist record.")
    selected = max(rankings, key=lambda x: rankings[x][0])
    if rankings[selected][0] <= TIE_MPA:
        selected = min(rankings, key=lambda x: rankings[x][1])
    require(selected == xf, f"{label}: nominal finalist does not match the frozen selection.")
    quantity, ratio, _ = shape_geometry(case, xd)
    online = number(arm["online_seconds"], label, nonnegative=True)
    require(online + 1.e-6 >= sum(solve_seconds.values()), f"{label}: C/F time exceeds recording window.")
    return {
        "start_shape": xs, "nominated_shape": xf, "delivered_shape": xd, "reference_accepted": accepted,
        "nominated_R_peak_MPa": rf, "delivered_R_peak_MPa": rd, "delivered_F_peak_MPa": fine[xd],
        "nominated_R_minus_F_MPa": rf - fine[xf],
        "geometry_ratio": ratio, "physical_geometry_quantity": quantity,
        "online_seconds_before_final_R": online, "coarse_fine_iga_seconds": solve_seconds,
    }


def validate_unit(case, seed, trace, independent, protocol, excluded, expected_tasks):
    require(trace["case"] == case and trace["seed"] == trace["training_seed"] == seed
            and trace["verification_spacing_mm"] == REFERENCE[case],
            f"{case} seed {seed}: search identity does not match the launched unit.")
    hashes = protocol["data_sha256"][case]
    names = {"source_sha256": "archive", "paired_sha256": "paired", "target_archive_sha256": "target_archive",
             "excluded_target_archive_sha256": "exclude_target_archive", "regional_labels_sha256": "regional_labels"}
    require(all(trace[logged] == hashes[configured] for logged, configured in names.items())
            and int(trace["excluded_training_geometry_count"]) == len(excluded),
            f"{case} seed {seed}: incorrect training or archive exclusion history.")
    require([t["name"] for t in trace["tasks"]] == expected_tasks, f"{case} seed {seed}: task list mismatch.")
    arms, references = {}, set()
    rounded_archive = {key(x) for x in excluded}
    for task in trace["tasks"]:
        name = task["name"]
        limit, loads = TASKS[case][name]
        require(task["limit"] == limit and tuple(map(tuple, task["loads"])) == loads
                and [m["method"] for m in task["methods"]] == list(METHODS),
                f"{case} seed {seed} {name}: load, limit or methods differ from the frozen protocol.")
        for row in task["methods"]:
            label = f"{case} seed {seed} {name} {row['method']}"
            record = audit_arm(case, limit, row, rounded_archive, label)
            require(row["reference_start"] == task["methods"][0]["reference_start"],
                    f"{label}: methods do not share the reference start.")
            arms[name, row["method"]] = record
            references.update((record["start_shape"], record["nominated_shape"]))
    require(len(references) == trace["distinct_verification_solves"],
            f"{case} seed {seed}: distinct reference solve count is inconsistent.")
    results, repeated = {}, {}
    for row in independent:
        name, method, spacing = row["task"], row["method"], float(row["grid_mm"])
        identifier = name, method, spacing
        label = f"{case} seed {seed} {name} {method} {spacing:g} mm"
        require(row["case"] == case and int(row["seed"]) == seed and (name, method) in arms
                and spacing in CASE_GRIDS[case] and identifier not in results,
                f"{label}: invalid or duplicate independent record.")
        x, _, _ = geometry_check(case, row, TASKS[case][name][0], label)
        require(x == arms[name, method]["delivered_shape"],
                f"{label}: independent record has a different returned geometry.")
        eq = number(row["relative_equilibrium_error"], label, nonnegative=True)
        require(eq <= EQUILIBRIUM_LIMIT, f"{label}: independent equilibrium tolerance failed.")
        peak = number(row["peak_mpa"], label, nonnegative=True)
        cache_key = name, spacing, x
        require(cache_key not in repeated or abs(repeated[cache_key] - peak) <= TIE_MPA,
                f"{label}: identical geometry gives conflicting independent stress.")
        repeated[cache_key] = peak
        results[identifier] = {"peak_MPa": peak, "relative_equilibrium_error": eq,
                               "row_elapsed_seconds": number(row["seconds"], label, nonnegative=True)}
    require(results.keys() == {arm + (g,) for arm in arms for g in CASE_GRIDS[case]},
            f"{case} seed {seed}: incomplete method/task/grid coverage.")
    for (task, method), row in arms.items():
        row["independent"] = {str(int(g)): results[task, method, g] for g in CASE_GRIDS[case]}
        row.update(case=case, seed=seed, task=task, method=method)
    return arms


def collect(run, data, partial):
    protocol_path = run / "protocol.json"
    protocol = read_json(protocol_path)
    phase = protocol["phase"]
    seeds = protocol["seed_order"]
    require(phase in ("pilot", "new_seeds") and list(METHODS) == protocol["method_order"]
            and protocol["solve_order"] == SCHEDULE and protocol["independent_points_per_span"] == 33
            and {name: tuple(g) for name, g in protocol["independent_grids_mm"].items()} == CASE_GRIDS,
            "Unsupported regional-kernel campaign protocol.")
    require(seeds and len(set(seeds)) == len(seeds), "Invalid campaign seed order.")
    excluded = audit_archives(data, protocol)
    arms, paired, missing, completed = [], [], [], []
    files = {}
    for seed in seeds:
        for case, grids in CASE_GRIDS.items():
            key_name = f"{case}_{seed}"
            folder = run / key_name
            expected = list(TASKS[case]) if phase == "new_seeds" else [protocol["tasks"][case]]
            expected_rows = len(expected) * len(METHODS) * len(grids)
            search_path, csv_path = folder / "search.json", folder / "independent.csv"
            absent = [p.name for p in (search_path, csv_path) if not p.is_file()]
            if absent:
                missing.append({"case": case, "seed": seed, "absent_files": absent})
                continue
            signature = file_hash(search_path), file_hash(csv_path)
            trace = read_json(search_path)
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                independent = list(csv.DictReader(stream))
            if len(independent) < expected_rows:
                missing.append({"case": case, "seed": seed, "independent_rows_read": len(independent),
                                "expected_rows": expected_rows})
                continue
            expected_hash = protocol.get("reused_decisions_sha256", {}).get(key_name)
            if expected_hash is not None:
                require(signature[0] == expected_hash, f"{key_name}: reused frozen search digest mismatch.")
            rows = validate_unit(case, seed, trace, independent, protocol, excluded[case], expected)
            require(signature == (file_hash(search_path), file_hash(csv_path)),
                    f"{key_name}: campaign files changed while being audited.")
            completed.append({"case": case, "seed": seed})
            files[key_name] = dict(zip(("search_sha256", "independent_sha256"), signature, strict=True))
            arms.extend(rows.values())
            for task in expected:
                for control in CONTROLS:
                    paired.append(pair(rows[task, NEURAL], rows[task, control]))
    require(partial or not missing, f"Campaign incomplete. Missing units: {missing}. Use --partial for a provisional audit.")
    return {"phase": phase, "planned_seeds": seeds, "complete": not missing, "completed_case_seeds": completed,
            "missing_case_seeds": missing, "whole_seed_count": sum(
                all({"case": c, "seed": s} in completed for c in CASE_GRIDS) for s in seeds),
            "protocol_sha256": file_hash(protocol_path), "case_files": files,
            "search_arms_checked": len(arms), "independent_records_checked": sum(len(r["independent"]) for r in arms),
            "archive_exclusion_counts": {c: {"raw_contours": len(v), "distinct_to_10_decimals": len({key(x) for x in v})}
                                         for c, v in excluded.items()},
            "stage_records": arms, "comparisons": summarize(paired)}


def pair(neural, control):
    case = neural["case"]
    dq = neural["physical_geometry_quantity"] - control["physical_geometry_quantity"]
    favorable = (dq <= GEOMETRY_TOL * NOMINAL[case] if case == "bracket" else dq >= -GEOMETRY_TOL * NOMINAL[case])
    diff = {g: value["peak_MPa"] - control["independent"][g]["peak_MPa"]
            for g, value in neural["independent"].items()}
    rdiff = neural["delivered_R_peak_MPa"] - control["delivered_R_peak_MPa"]
    return {"case": case, "seed": neural["seed"], "task": neural["task"], "kernel": control["method"],
            "neural_returned_shape": neural["delivered_shape"], "kernel_returned_shape": control["delivered_shape"],
            "independent_neural_minus_kernel_MPa": diff, "recorded_R_neural_minus_kernel_MPa": rdiff,
            "physical_geometry_neural_minus_kernel": dq, "geometry_no_penalty": bool(favorable),
            "neural_reverted": not neural["reference_accepted"], "kernel_reverted": not control["reference_accepted"]}


def summarize(pairs):
    groups = defaultdict(list)
    for row in pairs:
        groups[row["case"], row["kernel"]].append(row)
    results = []
    for (case, kernel), rows in groups.items():
        grids = {}
        for g in rows[0]["independent_neural_minus_kernel_MPa"]:
            values = [row["independent_neural_minus_kernel_MPa"][g] for row in rows]
            by_seed = defaultdict(list)
            for row, v in zip(rows, values, strict=True):
                by_seed[row["seed"]].append(v)
            grids[g] = {
                **effects(values), "seed_medians_MPa": {s: median(v) for s, v in by_seed.items()},
                "lower_without_geometry_penalty": sum(v < -TIE_MPA and row["geometry_no_penalty"]
                                                     for row, v in zip(rows, values, strict=True)),
                "lower_by_at_least_1MPa_without_geometry_penalty": sum(
                    v <= -ENGINEERING_MPA and row["geometry_no_penalty"] for row, v in zip(rows, values, strict=True)),
                "recorded_R_to_independent_order_reversals": sum(
                    direction(row["recorded_R_neural_minus_kernel_MPa"]) * direction(v) == -1
                    for row, v in zip(rows, values, strict=True)),
            }
        details = {"case": case, "kernel": kernel, "count": len(rows),
                   "seed_count": len({v["seed"] for v in rows}), "per_grid": grids,
                   "neural_reverted": sum(r["neural_reverted"] for r in rows),
                   "kernel_reverted": sum(r["kernel_reverted"] for r in rows), "pairs": rows}
        if case == "bracket":
            d = [tuple(r["independent_neural_minus_kernel_MPa"][g] for g in ("8", "7")) for r in rows]
            details["bracket_8_and_7"] = {
                "lower_on_both": sum(max(p) < -TIE_MPA for p in d),
                "lower_on_both_without_extra_mass": sum(max(p) < -TIE_MPA and r["geometry_no_penalty"]
                                                        for p, r in zip(d, rows, strict=True)),
                "lower_by_at_least_1MPa_on_both": sum(max(p) <= -ENGINEERING_MPA for p in d),
                "lower_by_at_least_1MPa_on_both_without_extra_mass": sum(
                    max(p) <= -ENGINEERING_MPA and r["geometry_no_penalty"] for p, r in zip(d, rows, strict=True)),
                "higher_by_at_least_1MPa_on_both": sum(min(p) >= ENGINEERING_MPA for p in d),
                "order_reversals": sum(direction(a) * direction(b) == -1 for a, b in d),
                "order_reversals_separated_by_1MPa_on_both": sum(
                    direction(a) * direction(b) == -1 and min(abs(a), abs(b)) >= ENGINEERING_MPA for a, b in d),
            }
        results.append(details)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--data", type=Path, help="Results root with C/F/R archives. Defaults to the campaign grandparent.")
    parser.add_argument("--partial", action="store_true", help="Allow incomplete case-seed units and mark each omission.")
    parser.add_argument("--output", type=Path, required=True, help="A new report outside the running campaign.")
    args = parser.parse_args()
    try:
        run = args.campaign.resolve(strict=True)
        output = args.output.resolve()
        require(not output.is_relative_to(run), "The audit output must be outside the live campaign.")
        report = collect(run, args.data or run.parent.parent, args.partial)
        report["definitions"] = {
            "stress": "Negative neural minus kernel favors the neural optimizer. Numerical tie threshold 1e-8 MPa.",
            "geometry": "Hatch quarter-opening in mm² and bracket added mass in kg, recalculated from CAD. Tolerance is 1e-8 of the case's nominal physical quantity.",
            "grouping": "Pairs share case, seed, envelope and geometry limit. The six tasks share model training within a seed. Pooled values are descriptive.",
            "timing": "Online time is the recorded elapsed search before final R; independent elapsed rows can include cached calculations and are unsuitable for end-to-end comparisons.",
        }
        with output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as failure:
        parser.exit(1, f"{failure}\n")
    print(f"{len(report['completed_case_seeds'])} complete case-seed units, "
          f"{len(report['missing_case_seeds'])} incomplete, {report['independent_records_checked']} checked grid records")
    for comparison in report["comparisons"]:
        print(comparison["case"], "vs", comparison["kernel"], comparison["count"], "paired conditions",
              {f"{g} mm": round(stats["median_MPa"], 4) for g, stats in comparison["per_grid"].items()})


if __name__ == "__main__":
    main()
