"""Calibrate BM-1, train the stress model, and run matched-budget shape search."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from .bm1 import BM1
from .geometry import NOMINAL, PROBE_VERSION, SEAM_OFFSETS, arc, edge_path, normalized, opening_area
from .search import Task, fine_check, geometry_record, perform_search


TASKS = tuple(Task(f"{load}_{area}", lower, upper, minimum)
              for load, lower, upper in (("light", 0., 0.5), ("nominal", 0.55, 1.), ("high", 0.90, 1.30))
              for area, minimum in (("clearance", 1.), ("larger_aperture", 1.003)))


def save_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify(options):
    base = normalized(NOMINAL)
    x, y, _, _ = arc(NOMINAL, np.linspace(0., 1., 41))
    radius_error = float(np.max(np.abs(np.hypot(x - 900., y - 300.) - 300.)))
    area_error = float(abs(opening_area(NOMINAL) - (1200. * 600. - 300.**2 * (1. - np.pi / 4.))))
    mesh_levels = []
    for spacing in options.spacings:
        solver = BM1(spacing, 401, 121)
        r = solver.evaluate(base)
        coordinates = np.column_stack(edge_path(NOMINAL, 401, 121)[:2])
        highest = int(np.argmax(r.stress.sum(axis=0)))
        mesh_levels.append({"spacing_mm": spacing, "free_dofs": r.free_dofs,
                            "plate_only_edge_peak_mpa": float(r.stress[0].max()),
                            "plate_and_stiffener_edge_peak_mpa": float(r.stress.sum(axis=0).max()),
                            "plate_and_stiffener_peak_xy_mm": coordinates[highest].tolist(),
                            "loaded_edge_max_ux_mm": float(r.edge_ux.sum(axis=1).max()),
                            "relative_equilibrium_residual": r.residual, "relative_axial_force_error": r.force_error,
                            "seconds": r.seconds})
    solver = BM1(64.)
    label_checks = []
    for center in (base, np.array([.61, -.4, .32]), np.array([.21, .8, -.47])):
        value = solver.evaluate(center, sensitivities=True)
        delta = 1.0e-4
        reference = np.stack([(solver.evaluate(center + h).stress - solver.evaluate(center - h).stress) / (2. * delta)
                              for h in delta * np.eye(3)], axis=-1)
        label_checks.append({"geometry": geometry_record(center), "spacing_mm": 64.0,
                             "relative_l2_error": float(np.linalg.norm(value.jacobian - reference) / np.linalg.norm(reference)),
                             "max_abs_error_mpa_per_normalized_parameter": float(np.max(np.abs(value.jacobian - reference)))})
    result = {"nominal": geometry_record(base), "nominal_circle_radius_abs_error_mm": radius_error,
              "nominal_opening_area_abs_error_mm2": area_error,
              "published": {"plate_and_stiffener_edge_peak_mpa": 209.0, "max_ux_mm": 1.506},
              "previous_abaqus_25mm": {"plate_and_stiffener_edge_peak_mpa": 208.78176879882812,
                                       "max_ux_mm": 1.505827784538269},
              "probe_version": PROBE_VERSION, "seam_offsets_mm": SEAM_OFFSETS.tolist(),
              "mesh_levels": mesh_levels, "central_difference_verification_of_jacobians": label_checks}
    save_json(options.output, result)
    last = mesh_levels[-1]
    print(f"Spacing {last['spacing_mm']:g} mm, peak {last['plate_and_stiffener_edge_peak_mpa']:.3f} MPa", flush=True)


def study(options):
    import torch

    from .operator import TEST_LOAD_RATIOS, TRAIN_LOAD_RATIOS, fit, score

    torch.set_num_threads(1)
    with np.load(options.labels) as dataset:
        values = {key: dataset[key] for key in dataset.files}
    if int(values.get("probe_version", 1)) != PROBE_VERSION:
        raise ValueError("Regenerate labels for the current seam-aware probe locations.")
    split = int(values["train_size"])
    arrays = tuple(values[key] for key in ("x", "stress", "jacobian"))
    inputs, held_out = ([a[:split] for a in arrays], [a[split:] for a in arrays])
    counts = int(values["corner_count"]), int(values["straight_count"])
    scores = {}
    models = {}
    configurations = (("neural_value", 0., 0.), ("neural_derivative", options.derivative_weight, 0.),
                      ("neural_goal", options.derivative_weight, options.goal_weight))
    for mode, weight, goal_weight in configurations:
        scores[mode] = []
        for seed in options.fit_seeds:
            model, fit_info = fit(*inputs, rank=options.rank, weight=weight,
                                  goal_weight=goal_weight, epochs=options.epochs, seed=seed)
            metrics = score(model, *held_out)
            scores[mode].append({**fit_info, **metrics})
            print(f"{mode}, seed {seed}, field RMSE {metrics['field_rmse_mpa']:.3f} MPa, "
                  f"relative field derivative error {metrics['jacobian_relative_l2']:.3f}, "
                  f"peak derivative error {metrics['envelope_jacobian_relative_l2']:.3f}", flush=True)
            if seed == options.fit_seeds[0]:
                models[mode] = model
                options.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"format_version": 1, "probe_version": PROBE_VERSION, "state_dict": model.state_dict(),
                            "sample_counts": counts,
                            "label_spacing_mm": float(values["spacing"]), "training": fit_info},
                           options.output.parent / f"{mode}.pt")
    models["unanchored_derivative"] = models["neural_derivative"]
    models["neural_secant"] = models["neural_goal"]
    runtime = BM1(options.online_spacing, *counts)
    reference = BM1(options.fine_spacing, 401, 121)
    recorded = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "torch": torch.__version__, "label_spacing_mm": float(values["spacing"]),
                "online_spacing_mm": options.online_spacing, "fine_spacing_mm": options.fine_spacing,
                "label_training_geometries": split, "label_test_geometries": len(arrays[0]) - split,
                "label_seed": int(values["seed"]), "label_wall_seconds": float(values["generate_seconds"]),
                "label_training_iga_seconds": float(values["solve_seconds"][:split].sum()),
                "label_max_residual": float(values["residuals"].max()),
                "label_max_force_error": float(values["force_errors"].max()),
                "online_budget_per_method": options.budget, "profile_sample_counts": counts,
                "probe_version": PROBE_VERSION, "seam_offsets_mm": SEAM_OFFSETS.tolist(),
                "fit_seed_for_search": options.fit_seeds[0], "held_out_scores": scores,
                "goal_training_load_ratios": TRAIN_LOAD_RATIOS, "goal_test_load_ratios": TEST_LOAD_RATIOS,
                "development_task": "light_clearance", "tasks": []}
    cache = {}
    methods = ("neural_secant", "neural_goal", "neural_derivative", "neural_value", "unanchored_derivative",
               "iga_sqp", "iga_cobyqa")
    for task in TASKS:
        if options.task and task.name not in options.task:
            continue
        results = []
        for name in methods:
            result = perform_search(runtime, task, options.budget, name, model=models.get(name))
            result["fine"] = fine_check(result, task, reference, cache)
            print(f"{task.name}, {name}, calls {result['online_calls']}, "
                  f"fine peak {result['fine']['delivered']['peak_mpa']:.3f} MPa", flush=True)
            results.append(result)
        recorded["tasks"].append({**asdict(task), "searches": results})
        save_json(options.output, recorded)


def search(options):
    import torch

    from .operator import StressOperator

    torch.set_num_threads(1)
    checkpoint = torch.load(options.model, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("probe_version", 1) != PROBE_VERSION:
        raise ValueError("Train a checkpoint for the current seam-aware probe locations.")
    model = StressOperator.restore(checkpoint)
    task = Task("custom", *options.load_interval, options.min_opening)
    fit_info = checkpoint["training"]
    method = "neural_goal" if fit_info.get("goal_weight") else "neural_derivative" if fit_info["derivative_weight"] else "neural_value"
    if options.secant:
        method = "neural_secant"
    result = perform_search(BM1(options.online_spacing, *checkpoint["sample_counts"]), task, options.budget,
                            method, model=model, start=normalized(options.start))
    result["fine"] = fine_check(result, task, BM1(options.fine_spacing, 401, 121), {})
    save_json(options.output, {"task": asdict(task), "online_spacing_mm": options.online_spacing,
                               "fine_spacing_mm": options.fine_spacing, **result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify_args = commands.add_parser("verify", help="replay the published BM-1 baseline and audit shape derivatives")
    verify_args.add_argument("--spacings", type=float, nargs="+", default=[100., 64., 40., 25., 16.])
    study_args = commands.add_parser("study", help="train and compare against direct IGA searches")
    study_args.add_argument("--labels", type=Path, required=True)
    study_args.add_argument("--epochs", type=int, default=320)
    study_args.add_argument("--rank", type=int, default=12)
    study_args.add_argument("--derivative-weight", type=float, default=0.60)
    study_args.add_argument("--goal-weight", type=float, default=0.30)
    study_args.add_argument("--fit-seeds", type=int, nargs="+", default=[47, 83, 113])
    study_args.add_argument("--task", nargs="+", choices=[task.name for task in TASKS])
    search_args = commands.add_parser("search", help="use a fitted model on an engineering task")
    search_args.add_argument("--model", type=Path, required=True)
    search_args.add_argument("--load-interval", nargs=2, type=float, default=[0.55, 1.0])
    search_args.add_argument("--min-opening", type=float, default=1.0)
    search_args.add_argument("--start", nargs=3, type=float, default=NOMINAL.tolist(), metavar=("RX", "RY", "WEIGHT"))
    search_args.add_argument("--secant", action="store_true", help="correct local slopes using earlier IGA trials")
    for command in (verify_args, study_args, search_args):
        command.add_argument("--output", type=Path, required=True)
    for command in (study_args, search_args):
        command.add_argument("--online-spacing", type=float, default=48.)
        command.add_argument("--fine-spacing", type=float, default=25.)
        command.add_argument("--budget", type=int, default=10)
    verify_args.set_defaults(run=verify)
    study_args.set_defaults(run=study)
    search_args.set_defaults(run=search)
    options = parser.parse_args()
    options.run(options)


if __name__ == "__main__":
    main()
