"""Check the release inventory and reproduce key comparisons from paired records."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TOL = 1e-8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_inventory():
    listed = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and name not in listed, "Invalid manifest path: " + name)
        listed[name] = digest
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
              if p.is_file() and p != ROOT / "SHA256SUMS" and ".git" not in p.relative_to(ROOT).parts
              and "__pycache__" not in p.relative_to(ROOT).parts}
    require(set(listed) == actual, "Inventory mismatch: " + str(sorted(set(listed) ^ actual)))
    for name, expected in listed.items():
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == expected, "File checksum mismatch: " + name)
    return len(listed)


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_key(row):
    return row["seed"], row["task"], row["campaign"]


def main_search():
    rows = read_csv("profile_transfer_20261130/single_mesh_four_repetitions.csv")
    independent = read_csv("profile_transfer_20261130/single_mesh_bracket_pair_checks.csv")
    check7 = {paired_key(r): r for r in independent}
    require(len(independent) == len(check7) == 72, "Unexpected 7 mm pair count")
    deltas = {}
    for case in ("hatch_flex", "bracket"):
        results = {}
        for row in rows:
            if row["case"] != case or row["method"] not in ("regional", "conditioned_kriging"):
                continue
            key = paired_key(row)
            arm = results.setdefault(key, {})
            require(row["method"] not in arm, "Duplicate search record")
            arm[row["method"]] = float(row["T"])
        require(len(results) == 72 and len({k[0] for k in results}) == 12, "Invalid seed/task coverage")
        deltas[case] = {k: v["regional"] - v["conditioned_kriging"] for k, v in results.items()}
    require(check7.keys() == deltas["bracket"].keys(), "Unmatched bracket pairs")
    for key, row in check7.items():
        require(math.isclose(deltas["bracket"][key], float(row["T"]), abs_tol=TOL), "8 mm cross-table mismatch")
    b7 = {k: float(v["V"]) for k, v in check7.items()}
    output = {}
    for label, data, wins, midpoint in [
        ("hatch_10mm", deltas["hatch_flex"], 69, -0.57),
        ("bracket_8mm", deltas["bracket"], 51, -1.11),
        ("bracket_7mm", b7, 50, -0.80),
    ]:
        count = sum(x < -TOL for x in data.values())
        med = round(median(data.values()), 2)
        require((count, med) == (wins, midpoint), label + " results changed")
        output[label] = {"paired_conditions": len(data), "lower": count, "median_neural_minus_kriging_MPa": med}
    b8 = deltas["bracket"]
    flips = sum(b8[k] * b7[k] < 0 for k in b8)
    require(flips == 11, "Unexpected change in bracket order")
    geometry = read_csv("design_value_review_20261130/paired_design_values.csv")
    counts = {"hatch_no_opening_loss": 0, "bracket_both_grids_no_mass_increase": 0, "bracket_both_at_least_1MPa_no_mass_increase": 0}
    seen = set()
    for row in geometry:
        case = row["case"]
        key = row["seed"], row["task"], row["cohort"]
        require((case, key) not in seen, "Duplicate geometry comparison")
        seen.add((case, key))
        delta = deltas[case][key]
        require(math.isclose(delta, float(row["T_delta_mpa"]), abs_tol=TOL), "Geometry pairing mismatch")
        if float(row["adverse_ratio"]) > TOL:
            continue
        if case == "hatch_flex":
            counts["hatch_no_opening_loss"] += int(delta < -TOL)
        else:
            counts["bracket_both_grids_no_mass_increase"] += int(max(delta, b7[key]) < -TOL)
            counts["bracket_both_at_least_1MPa_no_mass_increase"] += int(max(delta, b7[key]) <= -1)
    require(len(seen) == 144 and list(counts.values()) == [62, 22, 16], "Geometry joint outcomes changed")
    return dict(independent_mesh=output, bracket_pair_order_reversals=flips, paired_design_outcomes=counts)


def appendix_c():
    rows = read_csv("promotion_followup_20261130/choice_regret.csv")
    outcomes = read_csv("promotion_followup_20261130/outcomes.csv")
    minima = {}
    for r in outcomes:
        k = r["pool"], r["load"]
        minima[k] = min(float(r["V_mpa"]), minima.get(k, math.inf))
    require(len(minima) == 8, "Incomplete pool/load combinations")
    hits = {}
    for r in rows:
        k = r["pool"], r["load"]
        regret = float(r["V"]) - minima[k]
        require(math.isclose(regret, float(r["regret_V"]), abs_tol=TOL), "Invalid pool minimum or selection loss")
        item = hits.setdefault(r["method"], [0, 0])
        item[0] += int(abs(regret) < TOL)
        item[1] += 1
    require(hits == {"coarse":[3,8], "kernel_scalar":[7,8], "kernel_regional":[8,8],
                     "neural_scalar":[18,24], "neural_regional":[20,24], "measured_fine_audit":[6,8]},
            "Unexpected fixed-pool outcome")
    rows = read_csv("equal_mass_followup_20261130/matched_live/paired_returned_peaks.csv")
    paired = {}
    for row in rows:
        values = paired.setdefault(row["group"], {})
        require(row["method"] not in values, "Duplicate equal-mass result")
        values[row["method"]] = float(row["returned_7mm_mpa"])
    gains = [v["measured_coarse"] - v["kernel_regional"] for _, v in sorted(paired.items())]
    require([round(v, 2) for v in gains] == [3.06, 5.32, 12.21, 0.00], "Unexpected equal-mass result")
    return {"fixed_pool_minimum_hits_and_total": hits, "equal_mass_kernel_gain_over_coarse_MPa": [round(g, 2) for g in gains]}


if __name__ == "__main__":
    summary = {"files_verified": verify_inventory(), **main_search(), **appendix_c()}
    print(json.dumps(summary, indent=2))

