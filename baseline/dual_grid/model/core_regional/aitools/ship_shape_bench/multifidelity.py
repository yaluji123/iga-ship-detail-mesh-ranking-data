"""Interleave coarse and fine IGA and score frozen designs on a held-back grid."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from ..iga_hatch_opt.__main__ import save_json
from .benchmark import Benchmark
from .mf_surrogate import CoarsePosterior, FineDiscrepancy, FinePosterior
from .multifidelity_data import LEVELS, digest, evaluate, load_archive, solver
from .search import design_pool, feasible
from .surrogate import ArchiveModel, StressBasis, build_models


INTERLEAVED = "CFCCFCFCCF"
DELAYED = "CCCCCCFFFF"
PROMOTION_POLICIES = ("kriging_greedy", "neural_greedy", "kriging_lookahead", "neural_lookahead")
SCALAR_KRIGING = "scalar_kriging"


def next_vertex(benchmark, task, global_pool, visited, center, radius, seed, round_id):
    unit = 2. * qmc.Sobol(benchmark.dimension, scramble=True, seed=seed + 1009 * round_id).random_base2(6) - 1.
    axes = np.eye(benchmark.dimension)
    local = np.vstack((unit, 0.25 * unit, axes, -axes))
    local = feasible(benchmark, task, np.clip(np.asarray(center) + radius * local, -1., 1.))
    known = {tuple(np.round(x, 10)) for x in visited}
    output = []
    for x in np.vstack((global_pool, local)):
        key = tuple(np.round(x, 10))
        if key not in known:
            output.append(x)
            known.add(key)
    if not output:
        raise ArithmeticError(f"No affordable feasible trial remains in {task.name}.")
    return np.stack(output)


def improvement_scores(loss, loads, stress, variance, noise, decoder_modes, incumbent):
    combined = loads @ stress
    sd = np.sqrt(np.maximum(variance, 0.))
    scores, averages = [], []
    for i in range(0, len(stress), 40):
        block = slice(i, i + 40)
        draws = (sd[block, None, :] * noise) @ decoder_modes
        fields = combined[block, None, :, :] + draws.reshape(*draws.shape[:2], *combined.shape[1:])
        objective = loss(fields)
        scores.append(np.maximum(incumbent - objective, 0.).mean(axis=1))
        averages.append(objective.mean(axis=1))
    return np.concatenate(scores), np.concatenate(averages)


def acquisition(loss, loads, stress, variance, noise, decoder_modes, incumbent):
    e, m = improvement_scores(loss, loads, stress, variance, noise, decoder_modes, incumbent)
    choose = int(np.argmax(e) if e.max() > 1.0e-8 else np.argmin(m))
    return choose, {"expected_improvement_mpa": float(e[choose]), "predicted_peak_mpa": float(m[choose]),
                    "candidate_pool_size": len(stress)}


def promotion_acquisition(loss, loads, mean, coarse_var, delta, fine_var, coarse_noise,
                          fine_noise, decoder_modes, incumbent, eligible_ei, lookahead):
    """Compare the next fine decision with and without a new coarse observation."""
    combined = loads @ (mean + delta)
    coarse_sd = np.sqrt(np.maximum(coarse_var, 0.))
    fine_sd = np.sqrt(np.maximum(fine_var, 0.))
    expected, option, peak = [], [], []
    for start in range(0, len(mean), 8):
        batch = slice(start, start + 8)
        coarse_offset = (coarse_sd[batch, None, :] * coarse_noise) @ decoder_modes
        fine_offset = (fine_sd[batch, None, :] * fine_noise) @ decoder_modes
        block_shape = (len(coarse_offset), -1, *combined.shape[1:])
        conditional_mean = combined[batch, None, :, :] + coarse_offset.reshape(block_shape)
        draws = conditional_mean[:, :, None] + fine_offset.reshape(block_shape)[:, None, :]
        losses = loss(draws)
        conditional_ei = np.maximum(incumbent - losses, 0.).mean(axis=2)
        expected.append(conditional_ei.mean(axis=1))
        option.append(np.maximum(conditional_ei - eligible_ei, 0.).mean(axis=1))
        peak.append(losses.mean(axis=(1, 2)))

    e, v, m = np.concatenate(expected), np.concatenate(option), np.concatenate(peak)
    order = np.lexsort((m, -e, -v)) if lookahead else np.lexsort((m, -e))
    choose = int(order[0])
    return choose, {"kind": "promotion_lookahead" if lookahead else "marginal_fine_improvement",
                    "expected_improvement_mpa": float(e[choose]), "predicted_peak_mpa": float(m[choose]),
                    "candidate_pool_size": len(mean), "current_promotion_ei_mpa": float(eligible_ei),
                    "option_value_mpa": float(v[choose]),
                    "coarse_draws": len(coarse_noise), "fine_draws": len(fine_noise)}


def search(benchmark, task, models, delta, solvers, global_pool, reference_cache, seed, name):
    t0 = perf_counter()
    delayed = name == "kriging_delayed_fine"
    schedule = DELAYED if delayed else INTERLEAVED
    start = benchmark.feasible_start(task)
    basis = delta.basis
    scalar = name == SCALAR_KRIGING
    loads = np.ones((1, 1)) if scalar else np.asarray(task.loads)
    loss = scalar_loss if scalar else benchmark.combine_loss
    noise = ndtri(qmc.Sobol(len(basis.components), scramble=True, seed=seed + 8300).random_base2(4))
    promotion_study = scalar or name in PROMOTION_POLICIES
    if promotion_study:
        coarse_noise = ndtri(qmc.Sobol(len(basis.components), scramble=True, seed=seed + 9300).random_base2(4))
    _, decoder = basis.decoder(loads)
    modes = decoder.reshape(len(decoder), -1)
    # Records are keyed by exact coordinates. Each solver is invoked once per charged level and shape.
    coarse, fine, events = {}, {}, []
    radius = 0.42
    errors = np.ones(2) * .20

    for level in schedule:
        choose = {"kind": "shared_start"}
        if not coarse or level == "F" and not fine:
            x = start
        else:
            known_fine = list(fine)
            prior = FinePosterior(delta, known_fine, np.array([fine[key][0] - coarse[key][0] for key in known_fine]))
            measured = fine if fine else coarse
            center = min(measured, key=lambda key: measured[key][1])
            incumbent = measured[center][1]
            todo = [key for key in coarse if key not in fine]
            if level == "C":
                x_pool = next_vertex(benchmark, task, global_pool, coarse, center, radius, seed, len(coarse))
                neural_weight = float(np.clip(errors[0] / errors.sum(), .15, .85)) if len(models) == 2 else 0.
                model = CoarsePosterior(models, list(coarse), np.stack([r[0] for r in coarse.values()]), neural_weight)
                mean, variance = model.predict(x_pool)
                if promotion_study:
                    shift, uncertainty = prior.predict(x_pool)
                    eligible_ei = 0.
                    if name.endswith("_lookahead") and todo:
                        eligible_shift, eligible_var = prior.predict(np.asarray(todo))
                        eligible_stress = np.stack([coarse[key][0] for key in todo]) + eligible_shift
                        ei, _ = improvement_scores(loss, loads, eligible_stress, eligible_var, noise, modes,
                                                   incumbent)
                        eligible_ei = ei.max()
                    index, choose = promotion_acquisition(loss, loads, mean, variance, shift, uncertainty,
                                                          coarse_noise, noise, modes, incumbent, eligible_ei,
                                                          name.endswith("_lookahead"))
                elif not delayed:
                    shift, uncertainty = prior.predict(x_pool)
                    mean += shift
                    variance += uncertainty
            else:
                x_pool = np.asarray(todo)
                shift, variance = prior.predict(x_pool)
                mean = np.stack([coarse[key][0] for key in todo]) + shift
            if level == "F" or not promotion_study:
                index, choose = acquisition(loss, loads, mean, variance, noise, modes, incumbent)
                choose["kind"] = "coarse_expected_improvement" if delayed and level == "C" else "fine_expected_improvement"
            x = x_pool[index]
            if level == "C":
                choose["neural_prior_weight"] = neural_weight

        key = tuple(x)
        history = coarse if level == "C" else fine
        if key in history or benchmark.margin(x, task) < -1.e-8:
            raise ArithmeticError("A duplicate or infeasible IGA call would invalidate the comparison budget.")
        if level == "F" and key not in coarse:
            raise ArithmeticError("Every fine candidate must have a measured coarse stress field.")
        r, equilibrium = evaluate(solvers[level], x)
        value = float(benchmark.objective(r.stress, task))
        if level == "C" and len(models) == 2 and coarse:
            squared = model.forecast_errors(np.asarray(x)[None, :], r.stress)
            errors = .85 * errors + np.asarray(squared)
            choose["prequential_standardized_mse_kriging_neural"] = squared
        if level == "F" and fine:
            improved = value < min(t[1] for t in fine.values())
            radius = min(radius * 1.15, .75) if improved else max(radius * .83, .07)
        history[key] = (np.array([[value]]) if scalar else r.stress, value)
        events.append({"level": level, "normalized": list(key), "peak_mpa": value,
                       "geometry_ratio": benchmark.geometry_ratio(key), "equilibrium_error": equilibrium,
                       "iga_seconds": r.seconds, "selection": choose})

    return finish_search(benchmark, task, solvers, reference_cache, start, coarse, fine, events, schedule,
                         name, perf_counter() - t0)


def cached_reference(model, cache, x, span_points):
    key = x if span_points is None else (x, span_points)
    if key not in cache:
        cache[key] = evaluate(model, x, span_points=span_points)[0]
    return cache[key]


def finish_search(benchmark, task, solvers, reference_cache, start, coarse, fine, events, schedule, name, wall,
                  *, final_scores=None, span_points=None, finalist=None):
    if len(coarse) != 6 or len(fine) != 4:
        raise AssertionError("The recorded search did not use the fixed 6-coarse/4-fine budget.")
    if final_scores is not None and final_scores.keys() != fine.keys():
        raise ValueError("Dense recovery must be available for every measured fine candidate.")
    scores = {key: item[1] for key, item in fine.items()} if final_scores is None else final_scores
    if finalist is not None and (finalist not in scores or finalist == tuple(start)):
        raise ValueError("The finalist must be a distinct measured fine candidate.")
    frozen = min(scores, key=scores.get) if finalist is None else finalist

    def blind(x):
        r = cached_reference(solvers["R"], reference_cache, x, span_points)
        stress = r.stress if span_points is None else r.recovered_stress
        peak = float(benchmark.objective(stress, task))
        result = {"shape": benchmark.geometry(np.asarray(x)), "peak_mpa": peak, "iga_seconds": r.seconds}
        if span_points == 33:
            count = r.stress.shape[1]
            components = 3 if benchmark.is_bracket else 1
            reduced = stress[:, count:].reshape(stress.shape[0], -1, span_points, components)[:, :, ::2, :]
            subset = np.concatenate((r.stress, reduced.reshape(stress.shape[0], -1)), axis=1)
            result["span_refinement_change_mpa"] = peak - float(benchmark.objective(subset, task))
        return result

    rest, selected = blind(tuple(start)), blind(frozen)
    accepted = selected["peak_mpa"] <= rest["peak_mpa"] + 1.0e-10
    return {"method": name, "schedule": schedule, "calls": {"C": len(coarse), "F": len(fine)},
            "online_seconds": wall, "events": events, "coarse_best": list(min(coarse, key=lambda k: coarse[k][1])),
            "final_selection": "archive_probes" if final_scores is None else "dense_recovery",
            "fine_start_peak_mpa": scores[tuple(start)], "fine_selected_peak_mpa": scores[frozen],
            "reference_start": rest, "reference_frozen": selected, "reference_accepted": accepted,
            "delivered": selected if accepted else rest}


def scalar_loss(fields):
    return fields[..., 0, 0]


def fit_scalar_models(benchmark, task, archive, paired):
    training = slice(0, int(archive["train_size"]))
    matched = slice(0, int(paired["train_size"]))
    scores = benchmark.objective(archive["stress"][training], task)[:, None, None]
    basis = StressBasis(scores.mean(axis=0), np.maximum(scores.std(axis=0), 1.e-8), np.ones((1, 1)))
    kriging = ArchiveModel(SCALAR_KRIGING, archive["x"][training], scores, basis)
    coarse, fine = (benchmark.objective(paired[level][matched], task)[:, None, None] for level in ("coarse", "fine"))
    delta = FineDiscrepancy(basis, paired["x"][matched], coarse, fine)
    return kriging, delta


def run(args):
    import torch

    torch.set_num_threads(1)
    archive, paired = load_archive(args.archive), load_archive(args.paired)
    if str(paired["case"]) != args.case or str(paired["source_hash"]) != digest(args.archive):
        raise ValueError("The paired fine archive must match this coarse archive exactly.")
    fine_h, reference_h = LEVELS[args.case]
    if float(paired["fine_spacing"]) != fine_h:
        raise ValueError("The paired archive must use the locked fine search grid.")
    count, fine_count = int(archive["train_size"]), int(paired["train_size"])
    benchmark = Benchmark(args.case, archive)
    solvers = {"C": solver(args.case, archive, float(archive["spacing"])), "F": solver(args.case, archive, fine_h),
               "R": solver(args.case, archive, reference_h, dense=True)}
    tasks = [task for task in benchmark.tasks if not args.task or task.name in args.task]
    if not tasks or args.task and len(tasks) != len(set(args.task)):
        raise ValueError("Select tasks belonging to the named benchmark.")

    if args.scalar_control or args.method == SCALAR_KRIGING:
        result = {"case": args.case, "seed": args.seed, "online_budget": {"C": 6, "F": 4},
                  "training_geometries_coarse": count, "training_pairs_fine": fine_count, "tasks": []}
        reference_cache = {}
        for task in tasks:
            model, discrepancy = fit_scalar_models(benchmark, task, archive, paired)
            pool = design_pool(benchmark, task, args.seed, 8)
            row = search(benchmark, task, [model], discrepancy, solvers, pool, reference_cache, args.seed, SCALAR_KRIGING)
            result["tasks"].append({**asdict(task), "methods": [row]})
            print(f"{args.case} {args.seed} {task.name} {SCALAR_KRIGING}: "
                  f"fine {row['fine_selected_peak_mpa']:.3f}, blind {row['delivered']['peak_mpa']:.3f}", flush=True)
            save_json(args.output, result)
        return

    kriging, neural = build_models(archive["x"][:count], archive["stress"][:count], archive["jacobian"][:count],
                                   args.seed, epochs=260, rank=12, include_ablation=False)
    delta = FineDiscrepancy(kriging.basis, paired["x"][:fine_count], paired["coarse"][:fine_count], paired["fine"][:fine_count])
    adjustment, _ = FinePosterior(delta, [], np.array([])).predict(paired["x"][fine_count:])
    discrepancy = paired["fine"][fine_count:] - paired["coarse"][fine_count:]
    result = {"case": args.case, "seed": args.seed, "online_budget": {"C": 6, "F": 4},
              "spacings_mm": {"C": float(archive["spacing"]), "F": fine_h, "R": reference_h},
              "training_geometries_coarse": count, "training_pairs_fine": fine_count,
              "test_geometry_pairs": len(paired["x"]) - fine_count,
              "fine_training_iga_seconds": float(paired["per_shape_seconds"][:fine_count].sum()),
              "offline_seconds": {"neural_prior": neural.prior_seconds, "coarse_kriging": kriging.fit_seconds,
                                  "coarse_neural_residual": neural.fit_seconds, "fine_correction": delta.seconds},
              "fine_discrepancy_kernel": asdict(delta.kriging.kernel),
              "held_out_field_rmse_uncorrected_mpa": float(np.sqrt(np.mean(discrepancy**2))),
              "held_out_field_rmse_corrected_mpa": float(np.sqrt(np.mean((discrepancy - adjustment)**2))), "tasks": []}
    reference_cache = {}
    methods = (("multifidelity_kriging", [kriging]), ("multifidelity_neural", [kriging, neural]),
               ("kriging_delayed_fine", [kriging]))
    promotion_methods = tuple((name, [kriging, neural] if name.startswith("neural_") else [kriging])
                              for name in PROMOTION_POLICIES)
    if args.promotion_study:
        methods = promotion_methods + (methods[-1],)
    elif args.method:
        methods = tuple(entry for entry in methods + promotion_methods if entry[0] == args.method)
    for task in tasks:
        pool = design_pool(benchmark, task, args.seed, 8)
        task_result = {**asdict(task), "methods": []}
        for name, models in methods:
            row = search(benchmark, task, models, delta, solvers, pool, reference_cache, args.seed, name)
            print(f"{args.case} {args.seed} {task.name} {name}: "
                  f"fine {row['fine_selected_peak_mpa']:.3f}, blind {row['delivered']['peak_mpa']:.3f}", flush=True)
            task_result["methods"].append(row)
        result["tasks"].append(task_result)
        save_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(LEVELS), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--promotion-study", action="store_true",
                      help="Compare lookahead and marginal fine improvement with identical field draws.")
    mode.add_argument("--scalar-control", action="store_true",
                      help="Search with additive multifidelity Kriging of the peak stress.")
    mode.add_argument("--method", choices=(*PROMOTION_POLICIES, SCALAR_KRIGING, "kriging_delayed_fine",
                                           "multifidelity_kriging", "multifidelity_neural"),
                      help="Run a single optimizer instead of a comparison.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
