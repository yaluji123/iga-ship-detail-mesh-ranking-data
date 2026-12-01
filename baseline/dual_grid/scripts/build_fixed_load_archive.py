"""Recover fixed-load regional labels from previously stored signed stress fields."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SCHEMA = "bracket-fixed-load-standard-search-dense-verification-v1"
LOADS = np.array([[[1., 1.]], [[1., .5]]])
NAMES = tuple(f"{side}_{path}" for side in ("lower", "upper")
              for path in ("arc_12", "arc_35", "side_toe", "platform_toe"))
FILES = {
    "coarse": "bracket_span_20261129/archives/bracket_coarse_archive.npz",
    "paired": "bracket_span_20261129/archives/bracket_fine_archive.npz",
    "verification": "support_search_20261130/diverse_labels/bracket_decision_target.npz",
    "regions": "regional_search_20261130/bracket_separated_regions.npz",
    "native_record": "design_value_review_20261130/vertices/equal_norm_vertex_comparison.json",
}
DENSE_CACHE = "design_value_review_20261130/vertices/fields"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def regional_peaks(loads, signed, region):
    n = len(region)
    require(signed.shape[-2:] == (2, 3 * n) and np.isfinite(signed).all(),
            "Invalid double load basis or recovery support.")
    combined = (loads @ signed).reshape(*loads.shape[:-1], n, 3)
    sx, sy, shear = np.moveaxis(combined, -1, 0)
    vm = np.sqrt(np.maximum(sx*sx + sy*sy - sx*sy + 3*shear*shear, 0.))
    return np.stack([vm[..., region == i].max(axis=(-2, -1)) for i in range(len(NAMES))], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = [args.output, args.output.with_suffix(".json")]
    require(args.output.suffix == ".npz" and all(not p.exists() for p in expected),
            "Choose an unused .npz output and sidecar location.")
    paths = {k: args.results / v for k, v in FILES.items()}
    hashes = {k: digest(f) for k, f in paths.items()}
    coarse, paired, truth, archive = [load(paths[k]) for k in ("coarse", "paired", "verification", "regions")]
    record = json.loads(paths["native_record"].read_text(encoding="utf-8"))
    require(str(paired["source_hash"]) == hashes["coarse"] and
            str(truth["source_sha256"]) == hashes["coarse"] and
            str(truth["paired_sha256"]) == hashes["paired"] and
            str(archive["source_sha256"]) == hashes["coarse"] and
            str(archive["paired_sha256"]) == hashes["paired"] and
            str(archive["verification_sha256"]) == hashes["verification"] and
            record["coarse_archive_sha256"] == hashes["coarse"] and
            record["regional_archive_sha256"] == hashes["regions"],
            "Input hash lineage does not match.")
    x = archive["x"]
    require(np.array_equal(x, truth["x"]) and len(np.unique(x, axis=0)) == len(x) == len(record["rows"]) == 44
            and np.array_equal(x[:int(paired["train_size"])], paired["x"][:int(paired["train_size"])]),
            "Verification geometry order, identity, or training coverage differs.")
    require(tuple(archive["names"]) == tuple(record["regions"]) == NAMES and
            np.array_equal(archive["grids_mm"], [72., 18., 9.]) and
            float(truth["target_spacing"]) == float(record["grid_mm"]) == 9. and
            int(truth["target_points"]) == int(record["span_points"]) == 33 and
            np.array_equal(archive["loads"], truth["span_loads"]),
            "Archive recovery layout or resolution differs.")
    n = int(coarse["probe_count"])
    standard_regions = np.repeat(np.arange(len(NAMES)), (n, n, 3, 3) * 2)
    targets, standard_c, standard_f = [], [], []
    source_fields = {}
    old_errors, new_errors, standard_errors = [], [], []
    for i, (geometry, check) in enumerate(zip(x, record["rows"], strict=True)):
        relpath = Path(DENSE_CACHE) / f"row_{i:02d}.npz"
        path = args.results / relpath
        raw = load(path)
        region = raw["region_id"]
        signed = raw["signed_probe_mpa"]
        require(int(raw["row"]) == check["row"] == i and
                np.array_equal(raw["x"], geometry) and np.array_equal(check["x"], geometry) and
                int(raw["n_regular"]) == len(standard_regions) and
                len(region) > len(standard_regions) and
                np.array_equal(region[:len(standard_regions)], standard_regions) and
                np.array_equal(np.unique(region), np.arange(len(NAMES))),
                f"Invalid 9 mm field identity or region support at row {i}.")
        regular_signed = signed[:, :3 * len(standard_regions)]
        standard_errors.append(float(np.max(abs(regular_signed - archive["target_signed_standard_MPa"][i]))))
        old = regional_peaks(archive["loads"], signed, region)
        old_errors.append(float(np.max(abs(old - archive["target_region_MPa"][i]))))
        target = regional_peaks(LOADS, signed, region)
        new_errors.append(float(np.max(abs(target - np.asarray(check["exploratory_dense"])))))
        targets.append(target)
        standard_c.append(regional_peaks(LOADS, archive["coarse_signed_standard_MPa"][i], standard_regions))
        standard_f.append(regional_peaks(LOADS, archive["fine_signed_standard_MPa"][i], standard_regions))
        source_fields[relpath.as_posix()] = digest(path)
    errors = {"stored_standard_field_max_abs_mpa": max(standard_errors),
              "original_native_region_labels_max_abs_mpa": max(old_errors),
              "fixed_load_native_region_labels_max_abs_mpa": max(new_errors)}
    require(max(errors.values()) <= 1.e-7, f"Stress field provenance check failed: {errors}")
    payload = {"schema": SCHEMA, "x": x, "names": archive["names"], "grids_mm": archive["grids_mm"],
               "loads": LOADS, "target_region_MPa": np.asarray(targets),
               "coarse_standard_region_MPa": np.asarray(standard_c),
               "fine_standard_region_MPa": np.asarray(standard_f),
               "coarse_signed_standard_MPa": archive["coarse_signed_standard_MPa"],
               "fine_signed_standard_MPa": archive["fine_signed_standard_MPa"],
               "target_points": truth["target_points"], "n_standard_probes": len(standard_regions),
               "source_sha256": hashes["coarse"], "paired_sha256": hashes["paired"],
               "source_regional_sha256": hashes["regions"], "source_target_sha256": hashes["verification"],
               "mass_ratio": np.asarray([r["mass_ratio"] for r in record["rows"]]),
               "row": np.arange(len(x))}
    payload["target_peak"] = payload["target_region_MPa"].max(axis=-1)
    out, manifest = expected
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as handle:
        np.savez_compressed(handle, **payload)
    summary = {
        "schema": SCHEMA, "archive": out.name, "sha256": digest(out),
        "fixed_loads_hydrostatic_equipment": LOADS[:, 0].tolist(),
        "geometry_count": len(x), "new_iga_solves": 0, "verification_grid_mm": 9.,
        "verification_support": "Native 9 mm standard plus 33 stations per span.",
        "search_support": "Regional C/F feature values on shared 336 standard points at 72/18 mm.",
        "source_files": {FILES[k]: v for k, v in hashes.items()},
        "source_dense_fields": source_fields,
        "range_evidence": {str(limit): int((payload["mass_ratio"] <= limit + 1.e-8).sum())
                           for limit in (.95, 1.05)},
        "validation": errors,
        "verification_label_count": int(payload["target_region_MPa"].size),
        "original_verification_label_count_crosschecked": int(archive["target_region_MPa"].size),
    }
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(out.name, summary["sha256"], errors, summary["range_evidence"])


if __name__ == "__main__":
    main()
