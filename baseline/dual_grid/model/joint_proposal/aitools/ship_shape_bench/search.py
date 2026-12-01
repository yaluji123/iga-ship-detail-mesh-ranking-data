"""Equal-call composite expected improvement on signed structural stress fields."""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .surrogate import OnlineModel


def design_pool(benchmark, task, seed, exponent):
    frame = qmc.Sobol(benchmark.dimension, scramble=True, seed=seed)
    bulk = 2. * frame.random_base2(exponent) - 1.
    faces = bulk[::3].copy()
    dimensions = (np.arange(len(faces)) // 2) % benchmark.dimension
    faces[np.arange(len(faces)), dimensions] = np.where(np.arange(len(faces)) % 2, 1., -1.)
    grid = np.asarray(list(product((-1., 0., 1.), repeat=benchmark.dimension)))
    return feasible(benchmark, task, np.vstack((bulk, faces, grid)))


def feasible(benchmark, task, x):
    return np.asarray([point for point in x if benchmark.margin(point, task) >= -1.0e-9]).reshape(-1, benchmark.dimension)


def gain(benchmark, model, candidate, decoder, noise, current):
    intercept, modes = decoder
    mu, sigma = model.predict(candidate)
    flattened = modes.reshape(len(modes), -1)
    acq, predicted, deviation = [], [], []
    for start in range(0, len(candidate), 40):
        batch = slice(start, start + 40)
        draw = mu[batch, None, :] + sigma[batch, None, :] * noise
        field = (draw @ flattened).reshape(len(draw), draw.shape[1], *intercept.shape) + intercept
        losses = benchmark.combine_loss(field)
        acq.append(np.maximum(0., current - losses).mean(axis=1))
        predicted.append(losses.mean(axis=1))
        deviation.append(losses.std(axis=1))
    return np.concatenate(acq), np.concatenate(predicted), np.concatenate(deviation)


def run_search(benchmark, task, trained, global_pool, *, budget, seed, draw_exponent, fine_cache):
    started = perf_counter()
    events, shapes, observations = [], [], []
    decoder = trained.basis.decoder(task.loads)
    normals = ndtri(qmc.Sobol(len(trained.basis.components), scramble=True, seed=seed + 8300).random_base2(draw_exponent))
    radius = 0.42
    key_seen = set()

    def evaluate(point, selection):
        if benchmark.margin(point, task) < -1.0e-8:
            raise ArithmeticError(f"An infeasible candidate was sent to IGA in {task.name}.")
        r, value, eq = benchmark.evaluate(point, task)
        shapes.append(point.copy())
        observations.append(r.stress)
        key_seen.add(tuple(np.round(point, 10)))
        events.append({"normalized": point.tolist(), "objective_mpa": value, "seconds": r.seconds,
                       "geometry_ratio": benchmark.geometry_ratio(tuple(point)), "relative_force_error": eq,
                       "selection": selection, "best_mpa": min(value, events[-1]["best_mpa"]) if events else value})
        return value

    start = benchmark.feasible_start(task)
    value = evaluate(start, {"kind": "shared_start"})
    best = 0
    for step in range(1, budget):
        inc = shapes[best]
        unit = 2. * qmc.Sobol(benchmark.dimension, scramble=True, seed=seed + 1009 * step).random_base2(6) - 1.
        local = np.vstack((unit, 0.25 * unit, np.eye(benchmark.dimension), -np.eye(benchmark.dimension)))
        local = feasible(benchmark, task, np.clip(inc + radius * local, -1., 1.))
        proposed = np.vstack((global_pool, local))
        unseen = []
        visited_pool = set(key_seen)
        for point in proposed:
            key = tuple(np.round(point, 10))
            if key not in visited_pool:
                unseen.append(point)
                visited_pool.add(key)
        candidates = np.asarray(unseen)
        if not len(candidates):
            raise ArithmeticError(f"Candidate pool ran out before {budget} IGA evaluations in {task.name}.")
        online = OnlineModel(trained, shapes, np.stack(observations))
        expected, mean, sigma = gain(benchmark, online, candidates, decoder, normals, value)
        index = int(np.argmax(expected)) if expected.max() > 1.0e-8 else int(np.argmin(mean))
        proposal = candidates[index]
        result = evaluate(proposal, {"kind": "composite_expected_improvement", "expected_improvement_mpa": float(expected[index]),
                                     "prediction_mean_mpa": float(mean[index]), "prediction_spread_mpa": float(sigma[index]),
                                     "radius": radius, "feasible_proposals": len(candidates)})
        if result < value:
            best = step
            value = result
            radius = min(radius * 1.15, 0.75)
        else:
            radius = max(radius * 0.83, 0.07)

    online_wall = perf_counter() - started

    def fine(x):
        key = tuple(x)
        cached = key in fine_cache
        if not cached:
            fine_cache[key] = benchmark.evaluate(x, task, fine=True)[0]
        r = fine_cache[key]
        output = {"shape": benchmark.geometry(x), "objective_mpa": float(benchmark.objective(r.stress, task)),
                  "seconds": r.seconds, "cache_hit": cached}
        if benchmark.is_bracket:
            output["frame_tip_mm_per_load"] = r.frame_tip_mm.tolist()
        return output

    first, selected = fine(start), fine(shapes[best])
    accepted = selected["objective_mpa"] <= first["objective_mpa"] + 1.0e-10
    return {"method": trained.name, "online_calls": len(events), "online_search_seconds": online_wall,
            "online_iga_seconds": sum(event["seconds"] for event in events), "events": events,
            "online_selected_trial": best, "fine_start": first, "fine_selected": selected,
            "fine_accepted": accepted, "delivered": selected if accepted else first}
