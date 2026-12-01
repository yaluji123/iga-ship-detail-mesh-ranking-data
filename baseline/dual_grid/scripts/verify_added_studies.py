"""Audit the added core comparison and 13621 paid fine-set mechanism records."""

import argparse
import ast
import csv
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "studies"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def near(a, b):
    return isclose(a, b, rel_tol=0., abs_tol=1.e-9)


def check_core(base):
    directory = STUDIES / "core_regional_controls"
    source = read(directory / "protocol.json")
    head = ROOT / "model/core_regional"
    for name, expected in source["source_sha256"].items():
        if sha(head / "aitools/ship_shape_bench" / name) != expected:
            raise ValueError(f"Unexpected core control source: {name}.")
    if base is None:
        return {"records_included": 162, "replay": "Provide the previous release data directory via --base-data."}
    with tempfile.TemporaryDirectory(prefix="paper5_core_verify_") as tmp:
        path = Path(tmp) / "core.json"
        cmd = [sys.executable, "-B", "-m", "aitools.ship_shape_bench.score_core_regional_study",
               str(directory), "--data", str(base), "--output", str(path)]
        subprocess.run(cmd, cwd=head, check=True, capture_output=True, text=True)
        snapshot, current = read(directory / "verified_comparisons.json"), read(path)
        for key in ("completed_case_seeds", "case_files", "comparisons", "stage_records"):
            if snapshot[key] != current[key]:
                raise ValueError(f"Fresh core replay differs in {key}.")
        return {"complete": current["complete"], "arms_verified": current["search_arms_checked"],
                "independent_grid_checks": current["independent_records_checked"]}


def check_fine_set():
    directory = STUDIES / "fine_set_audit_13621"
    protocol = read(directory / "protocol.json")
    witness = STUDIES / "joint_coarse_pilot_13621/13621"
    search, independent = witness / "search.json", witness / "independent.csv"
    if sha(search) != protocol["decision_sha256"] or sha(independent) != protocol["independent_sha256"]:
        raise ValueError("The 13621 mechanism audit belongs to a different decision or independent mesh book.")
    base = read(search)
    expected = {}
    for task in base["tasks"]:
        name = task["name"]
        for arm in task["methods"]:
            if arm["method"] in protocol["method_order"]:
                final = arm["delivered"]["shape"]["normalized"]
                fine = [e["normalized"] for e in arm["events"] if e["level"] == "F"]
                for i, x in enumerate(fine):
                    expected[name, arm["method"], i] = (x, x == final)
    with independent.open(encoding="utf-8", newline="") as f:
        retained = {(r["task"], ast.literal_eval(r["normalized"])): float(r["peak_mpa"])
                    for r in csv.DictReader(f) if float(r["grid_mm"]) == 7.}
    with (directory / "candidate_checks.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rep = read(directory / "candidate_checks.json")
    observed = {}
    for row, matching in zip(rows, rep, strict=True):
        key = row["task"], row["method"], int(row["F_sequence"])
        x = ast.literal_eval(row["x"])
        flag = row["released"] == "True"
        peak = float(row["7mm_peak_MPa"])
        typed = {**row, "F_sequence": key[2], "x": list(x), "released": flag, "7mm_peak_MPa": peak}
        if typed != matching or key in observed or expected[key] != (list(x), flag):
            raise ValueError("The fine-set record differs from a frozen F geometry.")
        if row["provenance"] == "frozen independent delivery" and not near(peak, retained[key[0], x]):
            raise ValueError("A reused physical peak differs from the 7 mm witness result.")
        observed[key] = peak, flag
    if observed.keys() != expected.keys() or len(observed) != 16:
        raise ValueError("The post-search fine sets are incomplete.")
    comparison = read(directory / "comparison.json")
    for pair in comparison["pairs"]:
        best, returned = [], []
        for method in protocol["method_order"]:
            rows = [(peak, flag) for (task, m, _), (peak, flag) in observed.items()
                    if task == pair["task"] and m == method]
            optimum = min(r[0] for r in rows)
            released, = [peak for peak, flag in rows if flag]
            rec = pair["methods"][method]
            if not (near(optimum, rec["best_of_paid_fine_set_MPa"]) and near(released, rec["returned_MPa"])
                    and near(released-optimum, rec["loss_from_return_choice_MPa"])):
                raise ValueError("The fine-set differential does not recover the declared reported peak.")
            best.append(optimum)
            returned.append(released)
        b = best[0] - best[1]
        r = returned[0] - returned[1]
        if not (near(b, pair["difference_in_fine_sets_MPa"]) and near(r, pair["returned_difference_MPa"])
                and near(r-b, pair["difference_in_selection_losses_MPa"])):
            raise ValueError("The attribution of the delivered gain to search and selection differs.")
    return {"archived_fine_candidates": len(observed), "comparison_conditions": len(comparison["pairs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-data", type=Path)
    args = parser.parse_args()
    print(json.dumps({"core_regional_controls": check_core(args.base_data), "pilot_fine_set": check_fine_set()}, indent=2))


if __name__ == "__main__":
    main()
