"""Produce verification-grid labels for the existing paired training shapes."""

import argparse
from pathlib import Path

import numpy as np

from .dense_data import write_archive
from .multifidelity_data import LEVELS, digest, envelope_peaks, evaluate, load_archive, solver


TARGET_SPACING = {"bracket": 9., "hatch_flex": 12.}
TARGET_POINTS = 33


def build(case, source, paired_path, output):
    archive, paired = load_archive(source), load_archive(paired_path)
    if str(paired["case"]) != case or str(paired["source_hash"]) != digest(source):
        raise ValueError("The fine archive must come from the identified coarse archive.")
    if float(paired["fine_spacing"]) != LEVELS[case][0]:
        raise ValueError("The fine grid differs from the paired study.")
    count = int(paired["train_size"])
    x = paired["x"][:count]
    if not np.array_equal(x, archive["x"][paired["rows"][:count]]):
        raise ValueError("The paired training rows disagree with the coarse geometries.")
    if not np.array_equal(archive["span_loads"], paired["span_loads"]):
        raise ValueError("Coarse and fine load envelopes differ.")
    spacing = TARGET_SPACING[case]
    model = solver(case, archive, spacing, dense=True)
    peaks, costs = [], []
    for i, geometry in enumerate(x, 1):
        response, _ = evaluate(model, geometry, span_points=TARGET_POINTS)
        peaks.append(envelope_peaks(archive["span_loads"], response.recovered_stress,
                                    is_bracket=case == "bracket"))
        costs.append(response.seconds)
        print(f"{case} {spacing:g} mm, training geometry {i}/{count}", flush=True)
    write_archive(output, {"case": case, "x": x, "train_size": count, "target_spacing": spacing,
                           "target_points": TARGET_POINTS, "span_loads": archive["span_loads"],
                           "source_sha256": digest(source), "paired_sha256": digest(paired_path),
                           "target_peak": np.asarray(peaks), "per_shape_seconds": np.asarray(costs)})


def read_target(path, case, source, paired_path, paired):
    target = load_archive(path)
    count = int(paired["train_size"])
    if (str(target["case"]) != case or str(target["source_sha256"]) != digest(source) or
            str(target["paired_sha256"]) != digest(paired_path)):
        raise ValueError("Use the target labels from these exact paired IGA archives.")
    total = int(target["train_size"])
    if (total < count or int(target.get("paired_train_size", total)) != count or
            len(target["x"]) != total or not np.array_equal(target["x"][:count], paired["x"][:count]) or
            not np.array_equal(target["span_loads"], paired["span_loads"]) or
            float(target["target_spacing"]) != TARGET_SPACING[case] or int(target["target_points"]) != TARGET_POINTS):
        raise ValueError("The target labels use an incompatible geometry, load or grid.")
    if len(np.unique(target["x"], axis=0)) != total or not np.isfinite(target["x"]).all():
        raise ValueError("The target geometries must be distinct and finite.")
    for level, labels in (("coarse", paired["coarse_span_peak"][:count]), ("fine", paired["fine_span_peak"][:count])):
        target.setdefault(f"{level}_peak", labels)
        if not np.array_equal(target[f"{level}_peak"][:count], labels):
            raise ValueError("The coarse and fine peaks must retain the original paired data.")
    shape = total, len(target["span_loads"])
    if any(target[f"{level}_peak"].shape != shape or not np.isfinite(target[f"{level}_peak"]).all()
           for level in ("coarse", "fine", "target")):
        raise ValueError("Expected a finite coarse, fine and target peak for each geometry and load.")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(TARGET_SPACING), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.case, args.archive, args.paired, args.output)


if __name__ == "__main__":
    main()
