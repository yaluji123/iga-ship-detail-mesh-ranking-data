"""Verify frozen matched-mass search records and compare their delivered 8/7 mm peaks."""

import argparse
import ast
from collections import Counter
import csv
from functools import lru_cache
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from . import bracket_geometry
from .equal_mass_domain import EqualMassBracketDomain, MASS_TOL_KG, TARGET_MASS_KG


LOADS = {(1., 1.), (1., .5)}
GRIDS = (8., 7.)
LEVELS = {"C": 72., "F": 18., "R": 9.}
SCHEDULE = "CFCCFCFCCF"
TIE_MPA = 1.e-8
ENGINEERING_MPA = 1.
GATE_TOL_MPA = 1.e-10
EQUILIBRIUM_LIMIT = 3.e-6
NOMINAL_MASS = bracket_geometry.bracket_mass(bracket_geometry.NOMINAL)
SHARED_START_UNIT = (.51, .52, .49)
DOMAIN = EqualMassBracketDomain()
SHARED_START_SHAPE = tuple(DOMAIN.shape(SHARED_START_UNIT))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def number(value, label, *, nonnegative=False):
    v = float(value)
    require(isfinite(v) and (not nonnegative or v >= 0.), f"{label}: invalid number {value!r}")
    return v


def coord(values, size, lo, hi):
    if isinstance(values, str):
        require(len(values) <= 300, "Unexpected length of CSV shape.")
        values = ast.literal_eval(values)
    require(len(values) == size, f"Expected a {size}-coordinate shape.")
    x = tuple(number(v, "coordinate") for v in values)
    require(all(lo - 1.e-12 <= v <= hi + 1.e-12 for v in x), "Coordinate outside the declared CAD box.")
    return x


@lru_cache(maxsize=8192)
def cad_mass(x):
    return bracket_geometry.bracket_mass(bracket_geometry.physical(x))


def shape_record(record, label):
    x = coord(record["normalized"], 4, -1., 1.)
    mass = cad_mass(x)
    require(abs(mass - TARGET_MASS_KG) <= MASS_TOL_KG, f"{label}: unequal CAD mass.")
    if "equal_mass_unit_coordinates" in record:
        unit = coord(record["equal_mass_unit_coordinates"], 3, 0., 1.)
        require(max(abs(a - b) for a, b in zip(DOMAIN.shape(unit), x, strict=True)) <= 1.e-8,
                f"{label}: CAD shape does not match the three-coordinate design record.")
    if "added_bracket_mass_kg" in record:
        require(abs(number(record["added_bracket_mass_kg"], label) - mass) <= MASS_TOL_KG,
                f"{label}: inaccurate recorded CAD mass.")
    if "added_mass_error_kg" in record:
        require(abs(number(record["added_mass_error_kg"], label) - (mass - TARGET_MASS_KG)) <= MASS_TOL_KG,
                f"{label}: inaccurate recorded CAD mass error.")
    if "geometry_ratio" in record:
        ratio = number(record["geometry_ratio"], label)
        require(abs(ratio * NOMINAL_MASS - mass) <= MASS_TOL_KG, f"{label}: inaccurate recorded mass ratio.")
    return x, mass


def load_record(record):
    loads = tuple(tuple(map(float, load)) for load in record["loads"])
    require(len(loads) == 1 and loads[0] in LOADS and record["limit"] == .95,
            f"Unexpected fixed load or mass ratio in {record['name']}.")
    return loads[0]


def validate_search(row, label):
    protocol = row["equal_mass_domain"]
    require(protocol["target_mass_kg"] == TARGET_MASS_KG and protocol["mass_tolerance_kg"] == MASS_TOL_KG
            and protocol["search_dimension"] == 3 and protocol["cad_dimension"] == 4
            and tuple(protocol["shared_start_unit_coordinates"]) == SHARED_START_UNIT,
            f"{label}: incompatible strict equal-mass design domain.")
    require(row["schedule"] == SCHEDULE and "".join(e["level"] for e in row["events"]) == SCHEDULE
            and row["calls"] == {"C": 6, "F": 4} and row["verification_calls"] == {"shared_start": 1, "finalist": 1},
            f"{label}: incorrect C/F/R budget.")
    coarse, fine = {}, {}
    elapsed = {"C": 0., "F": 0.}
    balance, geometry_error = [], []
    for event in row["events"]:
        x, mass = shape_record(event, label)
        geometry_error.append(abs(mass - TARGET_MASS_KG))
        level = event["level"]
        bank = coarse if level == "C" else fine
        require(x not in bank and (level == "C" or x in coarse),
                f"{label}: duplicate trial or fine solve before the corresponding coarse solve.")
        equilibrium = number(event["equilibrium_error"], label, nonnegative=True)
        require(equilibrium <= EQUILIBRIUM_LIMIT, f"{label}: C/F force balance failed.")
        balance.append(equilibrium)
        elapsed[level] += number(event["iga_seconds"], label, nonnegative=True)
        bank[x] = number(event.get("dense_peak_mpa", event["peak_mpa"]), label, nonnegative=True)

    start, nominated, delivered = (row[k] for k in ("reference_start", "reference_frozen", "delivered"))
    states = (start, nominated, delivered)
    checked = [shape_record(state["shape"], label) for state in states]
    xs, xn, xd = (x for x, _ in checked)
    ps, pn, pd = (number(state["peak_mpa"], label, nonnegative=True) for state in states)
    geometry_error.extend(abs(m - TARGET_MASS_KG) for _, m in checked)
    require(xs == SHARED_START_SHAPE == next(iter(coarse)) == next(iter(fine)) and xn in fine and xn != xs,
            f"{label}: incorrect shared start or ineligible finalist.")
    require(isclose(number(row["fine_selected_peak_mpa"], label), fine[xn], abs_tol=TIE_MPA, rel_tol=0.)
            and isclose(number(row["fine_start_peak_mpa"], label), fine[xs], abs_tol=TIE_MPA, rel_tol=0.)
            and isclose(number(row["fine_min_peak_mpa"], label), min(fine.values()), abs_tol=TIE_MPA, rel_tol=0.),
            f"{label}: inconsistent fine selection history.")
    accepted = row["reference_accepted"]
    require(isinstance(accepted, bool) and accepted == (pn <= ps + GATE_TOL_MPA)
            and delivered == (nominated if accepted else start),
            f"{label}: returned contour does not follow the measured 9 mm accept/revert rule.")
    picks = {}
    for entry in row["target_recommendation"]:
        x = coord(entry["normalized"], 4, -1., 1.)
        require(x not in picks and x in fine and x != xs, f"{label}: invalid recommendation geometry.")
        require(isclose(number(entry["fine_peak_mpa"], label), fine[x], abs_tol=TIE_MPA, rel_tol=0.),
                f"{label}: recommendation does not match the measured F solution.")
        picks[x] = (number(entry["expected_verified_improvement_mpa"], label),
                    number(entry["target_mean_mpa"], label))
    require(picks.keys() == (fine.keys() - {xs}), f"{label}: incomplete recommendation geometry coverage.")
    selected = max(picks, key=lambda p: picks[p][0])
    if picks[selected][0] <= TIE_MPA:
        selected = min(picks, key=lambda p: picks[p][1])
    require(xn == selected, f"{label}: frozen finalist differs from the recorded selection objective.")
    online = number(row["online_seconds"], label, nonnegative=True)
    require(online + 1.e-6 >= sum(elapsed.values()), f"{label}: C/F solver times exceed online elapsed time.")
    return {
        "start_shape": xs, "nominated_shape": xn, "delivered_shape": xd,
        "start_r9_MPa": ps, "nominated_r9_MPa": pn, "delivered_r9_MPa": pd,
        "reference_accepted": accepted,
        "fine_nominated_MPa": fine[xn], "fine_minimum_MPa": min(fine.values()),
        "nominated_reported_selection_mean_MPa": picks[xn][1],
        "nominated_reported_selection_gain_MPa": picks[xn][0],
        "nominated_fine_minus_best_observed_fine_MPa": fine[xn] - min(fine.values()),
        "r9_minus_fine_for_nominated_MPa": pn - fine[xn],
        "r9_nominated_minus_shared_start_MPa": pn - ps,
        "delivered_CAD_mass_kg": checked[2][1],
        "maximum_CAD_mass_error_kg": max(geometry_error), "max_C_F_force_balance_error": max(balance),
        "online_seconds_before_final_r9": online,
        "coarse_fine_iga_seconds": elapsed,
        "nominal_r9_shared_start_iga_seconds": number(start["iga_seconds"], label, nonnegative=True),
        "nominal_r9_finalist_iga_seconds": number(nominated["iga_seconds"], label, nonnegative=True),
    }


def read_independent(path, seed, known):
    points = {}
    seen = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = f"independent {seed} {row['task']} {row['method']}"
            identifier = row["task"], row["method"]
            grid = float(row["grid_mm"])
            key = identifier + (grid,)
            require(int(row["seed"]) == seed and identifier in known and grid in GRIDS and key not in seen,
                    f"{label}: foreign or duplicate CSV row.")
            arm = known[identifier]
            x, _ = shape_record(row, label)
            require(x == arm["delivered_shape"] and row["reference_accepted"] == str(arm["reference_accepted"]),
                    f"{label}: CSV shape or gate outcome differs from frozen decision.")
            peak = number(row["peak_mpa"], label, nonnegative=True)
            equilibrium = number(row["relative_equilibrium_error"], label, nonnegative=True)
            require(equilibrium <= EQUILIBRIUM_LIMIT, f"{label}: independent force balance failed.")
            cache_key = row["task"], grid, x
            require(cache_key not in points or abs(points[cache_key] - peak) <= TIE_MPA,
                    f"{label}: identical physical shape has inconsistent independent stress.")
            points[cache_key] = peak
            seen[key] = peak, equilibrium
    require(seen.keys() == {key + (spacing,) for key in known for spacing in GRIDS},
            f"Seed {seed}: missing independent verification results.")
    return seen


def load_campaign(directory):
    protocol_path = directory / "protocol.json"
    manifest_path = directory / "frozen_decisions.json"
    protocol, manifest = map(read_json, (protocol_path, manifest_path))
    seeds, methods, task_order = (protocol[k] for k in ("seed_order", "method_order", "tasks"))
    require(protocol["protocol_only"] is False and protocol["solve_order"] == SCHEDULE
            and protocol["search_grids_mm"] == LEVELS and tuple(protocol["independent_grids_mm"]) == GRIDS
            and protocol["span_points"] == 33, "Unexpected frozen campaign grids, recovery or schedule.")
    require(seeds and len(seeds) == len(set(seeds)) and set(manifest) == set(map(str, seeds))
            and methods and len(methods) == len(set(methods)), "Incomplete campaign or invalid protocol seeds/methods.")
    tasks = {record["name"]: load_record(record) for record in task_order}
    require(len(task_order) == len(tasks) == 2 and set(tasks.values()) == LOADS, "Expected two distinct fixed loads.")
    arms, records, file_hashes, training = {}, [], {}, {}
    common_start = None
    for seed in seeds:
        search_path = directory / str(seed) / "search.json"
        csv_path = search_path.with_name("independent.csv")
        search_sha = file_hash(search_path)
        require(search_sha == manifest[str(seed)], f"Seed {seed}: frozen search SHA-256 mismatch.")
        search = read_json(search_path)
        require(search["seed"] == seed and [task["name"] for task in search["tasks"]] == list(tasks),
                f"Seed {seed}: search metadata disagrees with protocol.")
        training[seed] = number(search["offline_training"]["train_seconds"], f"seed {seed} training", nonnegative=True)
        known = {}
        for task in search["tasks"]:
            name = task["name"]
            require(load_record(task) == tasks[name] and [row["method"] for row in task["methods"]] == methods,
                    f"Seed {seed} {name}: different load or method order from protocol.")
            task_arms = []
            for row in task["methods"]:
                label = f"search {seed} {name} {row['method']}"
                arm = validate_search(row, label)
                common_start = arm["start_shape"] if common_start is None else common_start
                require(arm["start_shape"] == common_start, f"{label}: campaign changed the common starting contour.")
                known[name, row["method"]] = arm
                task_arms.append(arm)
            distinct = {common_start, *(arm["nominated_shape"] for arm in task_arms)}
            start_peak = task_arms[0]["start_r9_MPa"]
            require(task["distinct_verification_solves"] == len(distinct) and all(
                    arm["start_r9_MPa"] == start_peak for arm in task_arms),
                    f"Seed {seed} {name}: shared and distinct 9 mm records disagree.")
        independent = read_independent(csv_path, seed, known)
        for (name, method), arm in known.items():
            arm["seed"], arm["task"], arm["load"], arm["method"] = seed, name, tasks[name], method
            arm["independent"] = {}
            for spacing in GRIDS:
                peak, eq = independent[name, method, spacing]
                arm["independent"][str(int(spacing))] = {
                    "peak_MPa": peak, "equilibrium_error": eq,
                    "minus_9mm_for_same_delivered_shape_MPa": peak - arm["delivered_r9_MPa"],
                }
            records.append(arm)
            arms[seed, name, method] = arm
        file_hashes[seed] = {"frozen_search_sha256": search_sha, "independent_csv_sha256": file_hash(csv_path)}
    return protocol, tasks, arms, records, {
        "protocol_sha256": file_hash(protocol_path), "frozen_manifest_sha256": file_hash(manifest_path),
        "seed_files": file_hashes, "offline_neural_fields_fit_seconds_by_seed": training}


def direction(x):
    return (1 if x > TIE_MPA else -1) if abs(x) > TIE_MPA else 0


def effects(values):
    return {"n": len(values), "median_MPa": median(values), "min_MPa": min(values), "max_MPa": max(values),
            "lower": sum(direction(v) < 0 for v in values), "higher": sum(direction(v) > 0 for v in values),
            "ties": sum(direction(v) == 0 for v in values), "lower_by_at_least_1MPa": sum(v <= -ENGINEERING_MPA for v in values),
            "higher_by_at_least_1MPa": sum(v >= ENGINEERING_MPA for v in values)}


def comparison(protocol, tasks, table, candidate, control):
    require(candidate != control and {candidate, control} <= set(protocol["method_order"]),
            "Comparison requires two distinct method names from the campaign protocol.")
    paired = []
    for seed in protocol["seed_order"]:
        for task, load in tasks.items():
            a, b = (table[seed, task, name] for name in (candidate, control))
            d8 = a["independent"]["8"]["peak_MPa"] - b["independent"]["8"]["peak_MPa"]
            d7 = a["independent"]["7"]["peak_MPa"] - b["independent"]["7"]["peak_MPa"]
            d9 = a["delivered_r9_MPa"] - b["delivered_r9_MPa"]
            flip = direction(d8) * direction(d7) == -1
            paired.append({
                "seed": seed, "task": task, "load": load,
                "candidate_minus_control_delivery_9mm_MPa": d9,
                "candidate_minus_control_8mm_MPa": d8, "candidate_minus_control_7mm_MPa": d7,
                "strict_9_to_8_order_flip": direction(d9) * direction(d8) == -1,
                "strict_9_to_7_order_flip": direction(d9) * direction(d7) == -1,
                "strict_8_to_7_order_flip": flip,
                "engineering_8_to_7_order_flip": flip and min(abs(d8), abs(d7)) >= ENGINEERING_MPA,
                "same_delivered_contour": a["delivered_shape"] == b["delivered_shape"],
                "candidate_reverted_at_9mm": not a["reference_accepted"],
                "control_reverted_at_9mm": not b["reference_accepted"],
            })
    groups = []
    for task, load in tasks.items():
        values = [pair for pair in paired if pair["task"] == task]
        groups.append({"task": task, "load": load, **comparison_summary(values)})
    return {"candidate": candidate, "control": control, "by_load": groups,
            "descriptive_pooled": comparison_summary(paired), "paired_results": paired}


def comparison_summary(pairs):
    delta = [tuple(p[f"candidate_minus_control_{grid}mm_MPa"] for grid in (8, 7)) for p in pairs]
    counts = {}
    for key in ("strict_9_to_8_order_flip", "strict_9_to_7_order_flip", "strict_8_to_7_order_flip",
                "engineering_8_to_7_order_flip", "same_delivered_contour",
                "candidate_reverted_at_9mm", "control_reverted_at_9mm"):
        counts[key] = sum(p[key] for p in pairs)
    return {
        "pair_count": len(pairs),
        "9mm_delivery": effects([p["candidate_minus_control_delivery_9mm_MPa"] for p in pairs]),
        "8mm": effects([x[0] for x in delta]), "7mm": effects([x[1] for x in delta]),
        "lower_by_at_least_1MPa_on_both": sum(max(x) <= -ENGINEERING_MPA for x in delta),
        "higher_by_at_least_1MPa_on_both": sum(min(x) >= ENGINEERING_MPA for x in delta),
        **counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--against", action="append", required=True, metavar="METHOD")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        protocol, tasks, arms, records, proof = load_campaign(args.campaign)
        output = {
            "campaign": args.campaign.name,
            "validation": {**proof, "search_arms_verified": len(records), "independent_CSV_rows_verified": 2 * len(records),
                           "max_CAD_mass_error_kg": max(row["maximum_CAD_mass_error_kg"] for row in records)},
            "selection_objectives": protocol.get("selection_objectives", {}),
            "selection_mean_scope": "Recorded selection means and gains retain the method's objective semantics. F-to-R9 changes refer to the nominated contour. R9-to-independent changes refer to the actual returned contour.",
            "analysis_scope": "Negative candidate-minus-control favors the candidate. A numerical tie is within 1e-8 MPa. Both fixed tasks within a seed share training and are not independent replicates. Pooled values are descriptive.",
            "time_scope": "Pre-final R9 elapsed search includes acquisition, C/F solves and possible cache-miss time for the R9 shared start. R9 per-shape solver times are nominal and cacheable. Neural-field fit times are per seed. Independent CSV files do not record solver timing. End-to-end time and external archive generation cost are outside these comparisons.",
            "target_mass_kg": TARGET_MASS_KG, "engineering_difference_MPa": ENGINEERING_MPA,
            "comparisons": [comparison(protocol, tasks, arms, args.method, method) for method in dict.fromkeys(args.against)],
            "stage_records": records,
        }
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(output, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, SyntaxError, KeyError, TypeError, ValueError) as failure:
        parser.exit(1, f"{failure}\n")
    for result in output["comparisons"]:
        pooled = result["descriptive_pooled"]
        print(f"{result['candidate']} vs {result['control']}, {pooled['pair_count']} paired conditions",
              f"8 mm median {pooled['8mm']['median_MPa']:+.4f} MPa",
              f"7 mm median {pooled['7mm']['median_MPa']:+.4f} MPa",
              f"both meshes lower by >=1 MPa in {pooled['lower_by_at_least_1MPa_on_both']} conditions")


if __name__ == "__main__":
    main()
