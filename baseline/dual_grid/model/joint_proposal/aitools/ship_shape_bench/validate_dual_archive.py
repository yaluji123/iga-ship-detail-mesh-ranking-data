"""Audit 9/8 mm peak prediction on held-out bracket geometry groups."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .bracket_iga import von_mises
from .dense_support import DenseSupportCorrection, native_support_gaps
from .dual_grid_campaign import verified_secondary
from .neural_field import tensor
from .signed_conditioning import archive_cross_validation
from .signed_load_transfer import SignedLoadTransfer, regional_peaks
from .signed_transfer_screen import digest, get_train

import torch


LOADS = ((1., .5), (1., 1.), (1., 1.25))


def native_peaks(paths):
    values = []
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            signed = (np.asarray(LOADS) @ d["signed_probe_mpa"]).reshape(len(LOADS), -1, 3)
            values.append(von_mises(signed).max(axis=-1))
    return np.asarray(values)


def pair_metrics(truth, prediction, folds):
    """Only compare test geometries forecast with the very same trained fold."""
    eligible, wrong = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    for _, test in folds:
        a, b = np.triu_indices(len(test), 1)
        actual = truth[test[a]] - truth[test[b]]
        estimated = prediction[test[a]] - prediction[test[b]]
        relevant = np.abs(actual) >= 1.
        eligible += relevant.sum(axis=(0, 2))
        wrong += (relevant & (actual*estimated <= 0.)).sum(axis=(0, 2))
    return {"pairs_with_gap_at_least_1MPa": eligible.tolist(), "order_errors_at_that_gap": wrong.tolist()}


def evaluate(truth_field, truth_peaks, prediction, gap, sizes, folds):
    peaks = regional_peaks(tensor(prediction), tensor(LOADS), sizes).numpy()
    native = (peaks + gap).max(axis=-1)
    return {
        "signed_RMSE_MPa": np.sqrt(np.mean((prediction-truth_field)**2, axis=(0, 2, 3, 4))).tolist(),
        "native_peak_MAE_MPa": np.abs(native-truth_peaks).mean(axis=(0, 2)).tolist(),
        "native_peak_MAE_by_load_MPa": np.abs(native-truth_peaks).mean(axis=0).tolist(),
        **pair_metrics(truth_peaks, native, folds),
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--secondary-archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    x, fields, sizes, primary = get_train(args.data)
    v8, paths8, manifest = verified_secondary(args.secondary_archive, args.data, x, fields[2].shape)
    origin9 = args.data / "design_value_review_20261130/vertices/fields"
    paths9 = tuple(origin9/f"row_{i:02}.npz" for i in range(len(x)))
    gaps = (native_support_gaps(paths9, x, fields[2], sizes), native_support_gaps(paths8, x, v8, sizes))
    truth_field = np.stack((fields[2], v8), axis=1)
    truth_peaks = np.stack((native_peaks(paths9), native_peaks(paths8)), axis=1)
    a, b = np.triu_indices(len(x), 1)
    signs = truth_peaks[a] - truth_peaks[b]
    reversals = signs[:, 0] * signs[:, 1] < 0.
    evidence = {
        "archive_geometries": len(x), "grid_order_mm": [9., 8.], "load_coefficients": LOADS,
        "pairs_per_load": len(a), "archived_orders_reversed_by_mesh": reversals.sum(axis=0).tolist(),
        "reversals_with_gap_at_least_1MPa_on_both_grids": (
            reversals & (np.min(np.abs(signs), axis=1) >= 1.)
        ).sum(axis=0).tolist(),
        "primary_archive_sha256": digest(primary), "secondary_geometry_manifest_sha256": digest(manifest),
        "primary_dense_rows_sha256": {p.name: digest(p) for p in paths9},
        "validation": "Nested geometric folds with 9 mm near-neighbor exclusion. Dense gap correction is fitted on each outer training subset only.",
    }

    fitted = {}
    fold_identity = None
    measured_gap = np.empty((len(x), 2, len(LOADS), len(sizes)))
    for method in ("neural", "kernel"):
        prediction, folds = archive_cross_validation(x, *fields, secondary=v8, method=method)
        plan = [{"training": train.tolist(), "validation": test.tolist()} for train, test in folds]
        if fold_identity is None:
            fold_identity = plan
            for train, test in folds:
                subset = SignedLoadTransfer(x[train], *(y[train] for y in fields), secondary=v8[train])
                test_x = subset.inputs(tensor(x[test]), tensor(fields[0][test]))
                for mesh, gap in enumerate(gaps):
                    support = DenseSupportCorrection(subset.train_input, gap[train], fit_neural=False)
                    measured_gap[test, mesh] = support.predict(test_x, LOADS)["matern"].numpy()
        elif plan != fold_identity:
            raise ValueError("Both methods require the identical holdout geometry splits.")
        fitted[method] = {stage: evaluate(truth_field, truth_peaks, field, measured_gap, sizes, folds)
                          for stage, field in prediction.items()}
    evidence.update(folds=fold_identity, nested_predictions=fitted)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(fitted, indent=2))


if __name__ == "__main__":
    main()
