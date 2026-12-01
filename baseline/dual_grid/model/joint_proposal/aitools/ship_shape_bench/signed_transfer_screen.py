"""Freeze coarse-only predictions before opening the independent bracket labels."""
from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .neural_field import tensor
from .signed_load_transfer import FIT_LOADS, FIT_SEEDS, SignedLoadTransfer, regional_peaks
from .stress_regions import probe_sizes

import torch


LOADS = ((1., 1.), (1., .5))
METHODS = ("coarse_standard", "coarse_native", "signed_kriging", "signed_neural", "signed_neural_rank")


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def get_train(data):
    labels = data / "regional_search_20261130/bracket_separated_regions.npz"
    base = data / "bracket_span_20261129/archives/bracket_coarse_archive.npz"
    paired = base.with_name("bracket_fine_archive.npz")
    reference = data / "support_search_20261130/diverse_labels/bracket_decision_target.npz"
    train = read(labels)
    for key, path in (("source_sha256", base), ("paired_sha256", paired), ("verification_sha256", reference)):
        if str(train[key]) != digest(path):
            raise ValueError("Input archives do not match the signed field observations.")
    if (not np.array_equal(train["grids_mm"], (72, 18, 9)) or len(train["x"]) != 44
            or not np.array_equal(train["x"], read(reference)["x"])):
        raise ValueError("Expected the 44 archived regional transfer geometries.")
    sizes = probe_sizes("bracket", read(base))
    expected = (44, 2, sum(sizes) * 3)
    fields = tuple(train[f"{name}_signed_standard_MPa"] for name in ("coarse", "fine", "target"))
    if any(f.shape != expected for f in fields):
        raise ValueError("The training fields are missing corresponding signed probes.")
    return train["x"], tuple(f.reshape(44, 2, sum(sizes), 3) for f in fields), sizes, labels


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-support", action="store_true",
                        help="Learn an additional correction from archived native 9 mm span recovery.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    x, fields, sizes, lab = get_train(args.data)
    source = args.data / "promotion_followup_20261130"
    c_paths = [source / f"C_{pool}_{member}.npz" for pool in range(1, 5) for member in range(1, 6)]
    records = [read(p) for p in c_paths]
    trial_x = np.stack([r["x"] for r in records])
    coarse = tensor(np.stack([r["signed"] for r in records]).reshape(20, 2, sum(sizes), 3))
    if len(set(map(tuple, np.round(trial_x, 10)))) != 20 or set(map(tuple, np.round(trial_x, 10))) & set(map(tuple, np.round(x, 10))):
        raise ValueError("The test candidates must be distinct and absent from training.")
    protocol = {
        "training_file": lab.name, "training_sha256": digest(lab), "training_shapes": len(x),
        "coarse_screen_test_files": {p.name: digest(p) for p in c_paths},
        "fit_load_rank_coefficients": FIT_LOADS, "evaluation_load_coefficients": LOADS,
        "neural_seeds": FIT_SEEDS, "neural_epochs": 180, "standard_probes_per_shape": sum(sizes),
        "primary_score": "Regret in MPa of selected contour at 7 mm using native within-span stress recovery.",
        "selection": "Predict the 9 mm maximum on common standard probes using measured C fields only. For the neural ensemble, average the maximum of each reconstruction.",
        "kernel": "Common POD input and output coordinates then multi-output Matérn Kriging on signed C/F/R shared-probe observations.",
        "implementation": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("signed_load_transfer.py"))},
    }
    if args.dense_support:
        from .dense_support import DenseSupportCorrection, RATIOS, native_support_gaps
        directory = args.data / "design_value_review_20261130/vertices/fields"
        paths = [directory / f"row_{i:02}.npz" for i in range(len(x))]
        gaps = native_support_gaps(paths, x, fields[2], sizes)
        protocol["dense_support_fit_ratios"] = RATIOS.tolist()
        protocol["dense_fields_sha256"] = {p.name: digest(p) for p in paths}
        protocol["implementation"]["dense_support.py"] = digest(Path(__file__).with_name("dense_support.py"))
    save(args.output / "protocol.json", protocol)

    model = SignedLoadTransfer(x, *fields)
    signed_gp = model.fit_kernel()
    networks = {}
    fit_losses = {}
    for method in ("signed_neural", "signed_neural_rank"):
        networks[method], fit_losses[method] = model.fit_networks(ranking=method.endswith("_rank"))
    xt, loads = tensor(trial_x), tensor(LOADS)
    if args.dense_support:
        correction = DenseSupportCorrection(model.train_input, gaps)
    with torch.no_grad():
        predictions = {name: model.predict_networks(xt, coarse, estimators) for name, estimators in networks.items()}
        predictions["signed_kriging"] = model.predict_kernel(xt, coarse, signed_gp)
        forecast = {
            **{name: regional_peaks(v[:, :, 1], loads, sizes).amax(dim=-1).mean(dim=0).numpy()
               for name, v in predictions.items()},
            "coarse_standard": regional_peaks(coarse, loads, sizes).amax(dim=-1).numpy(),
            "coarse_native": np.stack([r["regions"].max(axis=-1) for r in records]),
        }
        fine_forecast = {name: regional_peaks(v[:, :, 0], loads, sizes).amax(dim=-1).mean(dim=0).numpy()
                         for name, v in predictions.items()}
        if args.dense_support:
            gap_estimates = correction.predict(model.inputs(xt, coarse), LOADS)
            for name in ("signed_kriging", "signed_neural"):
                sites = regional_peaks(predictions[name][:, :, 1], loads, sizes)
                for kind, add in gap_estimates.items():
                    forecast[f"{name}_dense_{kind}"] = (sites + add).amax(dim=-1).mean(dim=0).numpy()
    methods = (*METHODS, *(name for name in forecast if name not in METHODS))
    decision = []
    for pool in range(4):
        subset = slice(5 * pool, 5 * (pool + 1))
        for i in range(len(LOADS)):
            for name in methods:
                decision.append({"pool": pool + 1, "load": list(LOADS[i]), "method": name,
                                 "chosen": int(np.argmin(forecast[name][subset, i])) + 1,
                                 "predicted_peak_MPa": forecast[name][subset, i].tolist()})
    frozen = args.output / "frozen_predictions.json"
    save(frozen, {"fits": fit_losses, "rows": decision})
    frozen_hash = digest(frozen)

    # This is the first read of any fine or independent field from this pool.
    checked = {}
    label_paths = {}
    for grid in ("F", "T", "V"):
        paths = [source / (grid + p.name[1:]) for p in c_paths]
        truth = [read(p) for p in paths]
        if not np.array_equal(np.stack([r["x"] for r in truth]), trial_x):
            raise ValueError("The independent label and frozen geometry differ.")
        label_paths.update({p.name: digest(p) for p in paths})
        signed = tensor(np.stack([r["signed"] for r in truth]).reshape(20, 2, sum(sizes), 3))
        check = regional_peaks(signed, loads, sizes).numpy().max(axis=-1)
        native = np.stack([r["regions"].max(axis=-1) for r in truth])
        if not (np.isfinite(native).all() and (native >= check - 1.e-8).all()):
            raise ValueError("Malformed standard/native peak recovery.")
        checked[grid] = native, check
    report = []
    result = {}
    for name in methods:
        r = [d.copy() for d in decision if d["method"] == name]
        for d in r:
            i = LOADS.index(tuple(d["load"]))
            p = 5 * (d["pool"] - 1)
            for code, (native, standard) in checked.items():
                for support, outcome in (("native", native), ("standard", standard)):
                    z = outcome[p:p+5, i]
                    d[f"{code}_{support}_regret_MPa"] = float(z[d["chosen"] - 1] - z.min())
        report.extend(r)
        delta = [d["V_native_regret_MPa"] for d in r]
        result[name] = {"independent_native_hits": sum(v < 1.e-8 for v in delta), "pools_times_loads": len(delta),
                        "mean_native_regret_MPa": mean(delta), "worst_native_regret_MPa": max(delta),
                        "native_7mm_peak_MAE_MPa": float(np.abs(forecast[name] - checked["V"][0]).mean())}
        if "_dense_" not in name:
            result[name]["standard_7mm_peak_MAE_MPa"] = float(np.abs(forecast[name] - checked["V"][1]).mean())
        if name in fine_forecast:
            result[name]["standard_18mm_peak_MAE_MPa"] = float(np.abs(fine_forecast[name] - checked["F"][1]).mean())
    save(args.output / "summary.json", {"frozen_predictions_sha256": frozen_hash, "independent_label_sha256": label_paths,
                                      "native_7mm": result, "tests_are_historical_frozen_pools": True})
    with (args.output / "evaluated_choices.csv").open("w", newline="", encoding="utf-8") as volume:
        writer = csv.DictWriter(volume, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
