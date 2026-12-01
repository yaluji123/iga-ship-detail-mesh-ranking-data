"""Reproduce numeric checks from the archived records without an IGA solve."""

import argparse
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SECONDARY = ROOT / "data" / "secondary_8mm"
STUDIES = ROOT / "studies"
GEOMETRY = ROOT / "data" / "held_geometry_folds"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_files():
    manifest = ROOT / "SHA256SUMS"
    planned = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        digest, filename = row.split("  ", 1)
        path = (ROOT / filename).resolve()
        require(path.is_relative_to(ROOT.resolve()) and filename not in planned, "Invalid file manifest entry.")
        planned[filename] = digest
    actual = {path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file()
              and path != manifest and not {".git", "__pycache__"}.intersection(path.relative_to(ROOT).parts)}
    require(set(planned) == actual, "Archive file inventory differs from the checksum list.")
    for filename, digest in planned.items():
        require(sha(ROOT / filename) == digest, f"Checksum mismatch: {filename}")
    return len(planned)


def stresses(signed, loads, regions):
    comp = (loads @ signed).reshape(*loads.shape[:-1], -1, 3)
    sx, sy, tau = np.moveaxis(comp, -1, 0)
    vm = np.sqrt(np.maximum(sx * sx + sy * sy - sx * sy + 3. * tau * tau, 0.))
    return np.stack([vm[..., regions == j].max(axis=(-1, -2)) for j in range(8)], axis=-1)


def check_mesh_archive():
    manifest = read(SECONDARY / "summary.json")
    require(manifest["verified_rows"] == 44, "Expected 44 signed R8 rows.")
    with np.load(SECONDARY / "secondary_signed_standard.npz", allow_pickle=False) as standard, \
            np.load(SECONDARY / "reference_regional_peaks.npz", allow_pickle=False) as reference:
        original, fixed = [], []
        for i, x in enumerate(standard["x"]):
            name = f"row_{i:02d}.npz"
            path = SECONDARY / name
            require(sha(path) == manifest["row_sha256"][name], f"Original archive identity mismatch: {name}")
            with np.load(path, allow_pickle=False) as arrays:
                region = arrays["region_id"]
                field = arrays["signed_probe_mpa"]
                n = int(arrays["n_regular"])
                require(int(arrays["row"]) == i and np.array_equal(x, arrays["x"])
                        and n == 336 and field.shape == (2, len(region) * 3) and np.isfinite(field).all()
                        and np.array_equal(np.unique(region), np.arange(8)), f"Invalid recovery support: {name}")
                require(np.array_equal(field[:, :3*n], arrays["stress"])
                        and np.array_equal(field[:, :3*n], standard["signed_standard_MPa"][i]),
                        f"Standard probe field differs: {name}")
                require(0. <= float(arrays["equilibrium"]) <= 3.e-6, f"Force balance check failed: {name}")
                original.append(stresses(field, reference["loads"], region))
                fixed.append(stresses(field, standard["fixed_loads"], region))
        np.testing.assert_array_equal(standard["x"], reference["x"])
        original_error = float(np.max(np.abs(np.asarray(original) - reference["secondary_region_MPa"])))
        fixed_error = float(np.max(np.abs(np.asarray(fixed) - standard["fixed_region_MPa"])))
        require(max(original_error, fixed_error) <= 1.e-7, "Signed-field peak replay failed.")
    require(sha(SECONDARY / "protocol.json") == manifest["manifest_sha256"]
            and sha(SECONDARY / "secondary_signed_standard.npz") == manifest["standard_file_sha256"],
            "Original R8 protocol or standard field identity differs.")
    return {"rows": len(original), "original_regional_values": len(original)*3*8, "fixed_regional_values": len(fixed)*2*8,
            "original_peak_max_error_MPa": original_error, "fixed_peak_max_error_MPa": fixed_error}


def check_folds():
    report = read(GEOMETRY / "held_geometry_validation.json")
    with np.load(GEOMETRY / "observed_native_peaks.npz", allow_pickle=False) as arrays:
        actual, dist = arrays["peak_MPa"], arrays["geometry_distance_mm"]
        require(actual.shape == (44, 2, 3) and dist.shape == (44, 44)
                and np.isfinite(actual).all() and np.isfinite(dist).all()
                and np.array_equal(arrays["load_coefficients"], report["load_coefficients"]),
                "Invalid held-geometry observation arrays.")
    partition = []
    eligible = np.zeros(2, dtype=int)
    min_separation = float("inf")
    require(len(report["folds"]) == 5, "Expected five outer folds.")
    for fold in report["folds"]:
        train = np.asarray(fold["training"], dtype=int)
        test = np.asarray(fold["validation"], dtype=int)
        require(len(train) >= 20 and len(test)
                and len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test)
                and set(train).isdisjoint(test) and min(train.min(), test.min()) >= 0
                and max(train.max(), test.max()) < len(actual), "Invalid train/test partition.")
        np.testing.assert_array_equal(train, np.flatnonzero(~(dist[test] <= 9.).any(axis=0)))
        min_separation = min(min_separation, float(dist[np.ix_(train, test)].min()))
        partition.extend(test.tolist())
        i, j = np.triu_indices(len(test), 1)
        eligible += (np.abs(actual[test[i]] - actual[test[j]]) >= 1.).sum(axis=(0, 2))
    require(sorted(partition) == list(range(44)), "Outer folds must each validate a disjoint share of 44 geometries.")
    i, j = np.triu_indices(len(actual), 1)
    diff = actual[i] - actual[j]
    reverse = diff[:, 0] * diff[:, 1] < 0.
    require((reverse.sum(axis=0) == report["archived_orders_reversed_by_mesh"]).all() and
            ((reverse & (np.abs(diff).min(axis=1) >= 1.)).sum(axis=0)
             == report["reversals_with_gap_at_least_1MPa_on_both_grids"]).all(),
            "Archived measured rank reversals do not match the fold report.")
    for stages in report["nested_predictions"].values():
        for record in stages.values():
            require(np.array_equal(eligible, record["pairs_with_gap_at_least_1MPa"]) and
                    all(0 <= p <= q for p, q in zip(record["order_errors_at_that_gap"], eligible, strict=True)),
                    "Reported error counts do not match native pair denominators.")
    return {"geometries": 44, "outer_folds": 5, "min_training_validation_distance_mm": min_separation,
            "observed_eligible_pairs_for_9mm_and_8mm": eligible.tolist()}


def check_studies():
    result = {}
    input_manifest = read(STUDIES / "study_index.json")
    environment = {**os.environ, "PYTHONPATH": ""}
    with tempfile.TemporaryDirectory(prefix="paper5_dual_verify_") as path:
        for name, info in input_manifest.items():
            directory = STUDIES / name
            protocol = read(directory / "protocol.json")
            require(protocol["seed_order"] == info["seeds"]
                    and {int(p) for p in read(directory / "frozen_decisions.json")} == set(info["seeds"]),
                    f"Frozen seed coverage differs for {name}.")
            checkout = ROOT / "model" / info["code_tree"]
            for filename, expected in protocol["code_sha256"].items():
                require(sha(checkout / "aitools/ship_shape_bench" / filename) == expected,
                        f"Recorded source checksum differs for {name}/{filename}.")
            output = Path(path) / (name + ".json")
            first, *others = info["comparisons"]
            require(all(c[0] == first[0] for c in others), "Comparison candidates differ unexpectedly.")
            options = [arg for _, against in info["comparisons"] for arg in ("--against", against)]
            cmd = [sys.executable, "-B", "-m", "aitools.ship_shape_bench.score_dual_grid",
                   str(directory), "--method", first[0], *options, "--output", str(output)]
            subprocess.run(cmd, cwd=checkout, env=environment, check=True, capture_output=True, text=True)
            regenerated = read(output)
            stored = read(directory / "verified_comparisons.json")
            require(regenerated["comparisons"] == stored["comparisons"]
                    and regenerated["stage_records"] == stored["stage_records"],
                    f"Extracted comparison differs from stored aggregate: {name}")
            result[name] = {"seeds": info["seeds"], "independent_rows": regenerated["validation"]["independent_CSV_rows_verified"],
                            "paired_comparisons": len(regenerated["comparisons"])}
    return result


def check_inherited(base):
    with (ROOT / "BASE_DATA.csv").open(newline="", encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream))
    for entry in entries:
        path = base / entry["path_relative_to_base_data"]
        require(sha(path) == entry["sha256"], f"Inherited data checksum mismatch: {entry['path_relative_to_base_data']}")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-data", type=Path, help="Verify inherited numerical files against the prior release's data folder.")
    args = parser.parse_args()
    result = {"verified_files": verify_files(), "eight_mm_archive": check_mesh_archive(),
              "held_folds": check_folds(), "frozen_campaigns": check_studies()}
    if args.base_data is not None:
        result["inherited_files_verified"] = check_inherited(args.base_data)
    command = [sys.executable, "-I", "-B", str(ROOT / "scripts/verify_added_studies.py")]
    if args.base_data is not None:
        command.extend(("--base-data", str(args.base_data.resolve())))
    result["added_studies"] = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    origins = [sys.executable, "-I", "-B", str(ROOT / "scripts/verify_common_start_drops.py")]
    result["common_start_reductions"] = json.loads(subprocess.run(origins, check=True, capture_output=True, text=True).stdout)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
