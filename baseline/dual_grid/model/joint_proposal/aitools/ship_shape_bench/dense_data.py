"""Relabel a matched training archive at the verification probe densities."""

import argparse
from pathlib import Path

import numpy as np

from .multifidelity_data import DENSE_BRACKET, DENSE_HATCH, LEVELS, digest, evaluate, load_archive, solver


def write_archive(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **fields)
    temporary.replace(path)


def generate(case, coarse_path, fine_path, output):
    coarse, paired = load_archive(coarse_path), load_archive(fine_path)
    rows = paired["rows"]
    if str(paired["case"]) != case or str(paired["source_hash"]) != digest(coarse_path):
        raise ValueError("Use the original matching coarse and paired fine archives.")
    if not np.array_equal(paired["x"], coarse["x"][rows]) or float(paired["fine_spacing"]) != LEVELS[case][0]:
        raise ValueError("The fine rows do not match the coarse geometry manifest.")
    fine_output = output / f"{case}_fine_archive.npz"
    coarse_output = output / f"{case}_coarse_archive.npz"
    if output.resolve() in (coarse_path.resolve().parent, fine_path.resolve().parent):
        raise ValueError("Choose a separate destination for dense labels.")

    coarse_model = solver(case, coarse, float(coarse["spacing"]), dense=True)
    fine_model = solver(case, coarse, float(paired["fine_spacing"]), dense=True)
    a, b, balance, wall = [], [], [], []
    for i, x in enumerate(coarse["x"], 1):
        result, error = evaluate(coarse_model, x, tangents=True)
        a.append(result.stress)
        b.append(result.jacobian)
        balance.append(error)
        wall.append(result.seconds)
        if i % 24 == 0 or i == len(coarse["x"]):
            print(f"{case} coarse dense labels {i}/{len(coarse['x'])}", flush=True)
    counts = {"probe_count": DENSE_BRACKET} if case == "bracket" else dict(zip(
        ("corner_count", "straight_count"), DENSE_HATCH, strict=True))
    dense_coarse = dict(x=coarse["x"], stress=np.asarray(a), jacobian=np.asarray(b),
                        train_size=coarse["train_size"], spacing=coarse["spacing"], seed=coarse["seed"],
                        solve_seconds=wall, force_errors=balance, sparse_source_hash=digest(coarse_path), **counts)
    for key in ("derivative_step", "probe_version"):
        if key in coarse:
            dense_coarse[key] = coarse[key]
    write_archive(coarse_output, dense_coarse)

    f, wall, balance = [], [], []
    for i, x in enumerate(paired["x"], 1):
        result, error = evaluate(fine_model, x)
        f.append(result.stress)
        wall.append(result.seconds)
        balance.append(error)
        if i % 7 == 0 or i == len(rows):
            print(f"{case} fine dense labels {i}/{len(rows)}", flush=True)
    f = np.asarray(f)
    paired_low = dense_coarse["stress"][rows]
    if paired_low.shape != f.shape:
        raise ValueError("Both fidelities must have the same dense observation layout.")
    dense_fine = {**paired, "source_hash": digest(coarse_output), "sparse_source_hash": digest(fine_path),
                  "coarse": paired_low, "fine": f, "per_shape_seconds": wall, "balance": balance}
    dense_fine.pop("generation_seconds", None)
    write_archive(fine_output, dense_fine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(LEVELS), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.case, args.archive, args.paired, args.output)


if __name__ == "__main__":
    main()
