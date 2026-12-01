"""Kriging of signed, paired IGA stress fields with a moving-slot structure."""

from dataclasses import asdict, dataclass
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from .deck import LOWER, UPPER, stress_profiles
from .replay import TASK_NAMES, load_pair
from .study import write_json


LENGTHS = (0.20, 0.40, 0.80, 1.60)
NUGGETS = (1.0e-6, 1.0e-2, 5.0e-2)
GLOBAL_WEIGHTS = (0.0, 0.15, 0.50, 1.0)


def normalized_geometry(shapes):
    values = np.asarray(shapes, dtype=float)
    if values.ndim != 3 or values.shape[-1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Provide a finite array of geometries, edited slots and dimensions.")
    return (values - LOWER) / (UPPER - LOWER)


def matern(distance, length):
    scaled = np.sqrt(5.0) / length * distance
    return (1.0 + scaled + scaled**2 / 3.0) * np.exp(-scaled)


@dataclass(frozen=True)
class Kernel:
    length: float
    nugget: float
    local_index: int | None = None
    global_weight: float = 1.0

    def evaluate(self, left, right):
        weight = self.global_weight
        covariance = 0.0
        if weight:
            full = cdist(left.reshape(len(left), -1), right.reshape(len(right), -1))
            covariance += weight * matern(full, self.length)
        if weight < 1.0:
            local = cdist(left[:, self.local_index], right[:, self.local_index])
            covariance += (1.0 - weight) * matern(local, self.length)
        return covariance


def trend_system(values, kernel):
    covariance = kernel.evaluate(values, values)
    covariance.flat[::len(values)+1] += kernel.nugget
    inverse = cho_solve(cho_factor(covariance, lower=True), np.eye(len(values)))
    ones_weights = inverse.sum(axis=1)
    total = ones_weights.sum()
    precision = inverse - np.outer(ones_weights, ones_weights) / total
    return inverse, ones_weights, total, precision


class Kriging:
    """Shared geometry covariance with a constant trend for each output."""

    def __init__(self, values, responses, kernel, system=None):
        self.values = values.copy()
        self.kernel = kernel
        self.output_shape = responses.shape[1:]
        target = responses.reshape(len(responses), -1)
        if system is None:
            system = trend_system(values, kernel)
        inverse, ones_weights, total, precision = system
        self.inverse, self.ones_weights, self.trend_precision = inverse, ones_weights, total
        self.centre = ones_weights @ target / total
        self.coefficients = precision @ target
        self.variance = np.maximum(
            0.0, np.sum((target - self.centre) * self.coefficients, axis=0) / (len(values) - 1)
        ).reshape(self.output_shape)
        self.loo_rmse = float(np.sqrt(np.mean(
            (self.coefficients / np.diag(precision)[:, None])**2
        )))

    def predict(self, values):
        cross = self.kernel.evaluate(values, self.values)
        mean = (self.centre + cross @ self.coefficients).reshape((len(values), *self.output_shape))
        trend = (1.0 - cross @ self.ones_weights)**2 / self.trend_precision
        variance_factor = np.maximum(0.0, 1.0 - np.sum((cross @ self.inverse) * cross, axis=1) + trend)
        return mean, variance_factor


def tune_kriging(values, responses, local_index=None):
    if len(values) != len(responses) or len(values) < 3 or not np.isfinite(responses).all():
        raise ValueError("At least three paired finite observations are required.")
    target = np.reshape(responses, (len(values), -1))
    weights = GLOBAL_WEIGHTS if local_index is not None else (1.0,)
    best_score = np.inf
    best_kernel = best_system = None
    for length, nugget, weight in product(LENGTHS, NUGGETS, weights):
        kernel = Kernel(length, nugget, local_index, weight)
        system = trend_system(values, kernel)
        projection = system[-1]
        error = (projection @ target) / np.diag(projection)[:, None]
        score = np.mean(error**2)
        if score < best_score:
            best_score, best_kernel, best_system = score, kernel, system
    return Kriging(values, responses, best_kernel, best_system)


class SignedField:
    """Predict stress components first, before combining pressures and forming peaks."""

    def __init__(self, shapes, fields, edited_slots, partitioned, kernels=None):
        values = normalized_geometry(shapes)
        fields = np.asarray(fields, dtype=float)
        self.edited = tuple(edited_slots)
        if (fields.ndim != 5 or len(fields) != len(values) or fields.shape[-2] != 3
                or values.shape[1] != len(self.edited) or len(set(self.edited)) != len(self.edited)
                or any(i < 0 or i >= fields.shape[1] for i in self.edited)
                or not np.isfinite(fields).all()):
            raise ValueError("The field and edited slot labels must match the geometry.")
        self.centre = fields.mean(axis=0)
        self.global_model = None
        self.local_models = {}
        if partitioned:
            for variable, slot in enumerate(self.edited):
                if kernels is None:
                    model = tune_kriging(values, fields[:, slot], variable)
                else:
                    model = Kriging(values, fields[:, slot], kernels[slot])
                self.local_models[slot] = model
        else:
            self.global_model = tune_kriging(values, fields)

    def predict(self, shapes):
        values = normalized_geometry(shapes)
        if self.global_model is not None:
            return self.global_model.predict(values)[0]
        predicted = np.broadcast_to(self.centre, (len(values), *self.centre.shape)).copy()
        for slot, fitted in self.local_models.items():
            predicted[:, slot] = fitted.predict(values)[0]
        return predicted

    def kernel_summary(self):
        groups = {"all": self.global_model} if self.global_model is not None else self.local_models
        return {str(slot): {**asdict(model.kernel), "loo_rmse_mpa": model.loo_rmse}
                for slot, model in groups.items()}


def pressure_tasks(pressure_cases, added_pressures=()):
    base = np.asarray(pressure_cases, dtype=float)
    added = np.asarray(added_pressures, dtype=float)
    if base.ndim != 2 or len(base) < 4 or not np.isfinite(base).all():
        raise ValueError("Supply uniform pressure followed by at least three envelope vertices.")
    tasks = dict(zip(TASK_NAMES, (base[:1], base[1:2], base[-1:], base[1:]), strict=True))
    if added.size:
        if added.ndim != 2 or added.shape[1] != base.shape[1] or not np.isfinite(added).all():
            raise ValueError("The added pressures must use the same physical load basis.")
        tasks.update({f"unseen_pressure_{i+1}": row[None, :] for i, row in enumerate(added)})
    return tasks


def objectives(fields, tasks):
    batch = np.concatenate(tuple(tasks.values()))
    slot_peaks = stress_profiles(fields, batch).max(axis=-1)
    end = np.cumsum([len(cases) for cases in tasks.values()])
    parts = np.split(slot_peaks, end[:-1], axis=-1)
    peaks = np.stack([part.max(axis=-1) for part in parts], axis=-1)
    return peaks.max(axis=-2), peaks.argmax(axis=-2)


def prediction_metrics(predicted, actual, predicted_slots, fine_slots, groups, ids):
    errors = predicted - actual
    indices = np.argsort(predicted, kind="stable")
    first, second = np.triu_indices(len(actual), k=1)
    difference = actual[first] - actual[second]
    predicted_difference = predicted[first] - predicted[second]
    separated = np.abs(difference) > 1.0
    selected = int(indices[0])
    best = float(actual.min())
    return {
        "mae_mpa": float(np.mean(np.abs(errors))),
        "rmse_mpa": float(np.sqrt(np.mean(errors**2))),
        "max_underprediction_mpa": float(max(0.0, -errors.min())),
        "absolute_error_by_geometry_group_mpa": {
            group: float(np.mean(np.abs(errors)[groups == group])) for group in np.unique(groups)
        },
        "ordered_pairs_above_1_mpa": int(separated.sum()),
        "pairwise_accuracy_above_1_mpa": (
            float(np.mean((difference * predicted_difference)[separated] > 0)) if separated.any() else None
        ),
        "governing_slot_matches": (
            int(np.sum(predicted_slots == fine_slots)) if predicted_slots is not None else None
        ),
        "recommended_group": int(ids[selected]),
        "best_group": int(ids[int(actual.argmin())]),
        "top_one_regret_mpa": float(actual[selected] - best),
        "top_three_regret_mpa": float(actual[indices[:3]].min() - best),
    }


def read_field_archive(path):
    names = ("geometry_id", "shape_mm", "pressure_cases", "stations_mm", "stress_modes_mpa")
    with np.load(path, allow_pickle=False) as archive:
        if any(name not in archive for name in names):
            raise ValueError("The archive is missing a geometry, load or stress field label.")
        data = {name: archive[name] for name in names}
    values = data["stress_modes_mpa"]
    indices = data["geometry_id"]
    shapes = normalized_geometry(data["shape_mm"])
    cases = data["pressure_cases"]
    if (values.ndim != 5 or values.shape[0] != len(shapes) or values.shape[-2] != 3
            or cases.ndim != 2 or values.shape[-1] != cases.shape[-1]
            or data["stations_mm"].shape != values.shape[:3] + (2,)
            or indices.shape != (len(shapes),) or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices)
            or not all(np.isfinite(array).all() for array in data.values())):
        raise ValueError("The stress archive has inconsistent geometry, station or load labels.")
    return data


def fit_forecast(training_coarse, training_fine, query_coarse, plan, split):
    """Forecast the fixed split without opening or requiring any query fine labels."""
    _, train_shapes, train_cases, coarse, fine = load_pair(training_coarse, training_fine)
    query = read_field_archive(query_coarse)
    shapes = query["shape_mm"]
    cases = query["pressure_cases"]
    planned_shapes = np.asarray(plan[split]["physical_geometry_mm"])
    if not np.array_equal(cases, train_cases) or not np.array_equal(shapes, planned_shapes):
        raise ValueError("Prediction data do not match the fixed geometry and load split.")
    coordinates = np.concatenate((train_shapes, shapes)).reshape(len(train_shapes)+len(shapes), -1)
    if len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError("Training and prediction sets contain a shared geometry.")
    groups = np.repeat(("interior", "boundary"),
                       (plan[split]["interior_count"], plan[split]["boundary_count"]))
    if len(groups) != len(shapes):
        raise ValueError("Geometry group counts do not match.")
    tasks = pressure_tasks(cases, plan["added_pressure_combinations"] if split == "frozen_test" else ())
    residual = fine - coarse
    fixed_offset = residual.mean(axis=0)
    edited_slots = (0, 6)
    all_field = SignedField(train_shapes, residual, edited_slots, partitioned=False)
    local_field = SignedField(train_shapes, residual, edited_slots, partitioned=True)
    train_low = objectives(coarse, tasks)[0]
    train_high = objectives(fine, tasks)[0]
    scalar_settings = {}
    scalar_columns = []
    values = normalized_geometry(train_shapes)
    targets = normalized_geometry(shapes)
    coarse_query = query["stress_modes_mpa"]
    query_low, _ = objectives(coarse_query, tasks)
    for i, name in enumerate(tasks):
        model = tune_kriging(values, train_high[:, i] - train_low[:, i])
        scalar_columns.append(query_low[:, i] + model.predict(targets)[0])
        scalar_settings[name] = {**asdict(model.kernel), "loo_rmse_mpa": model.loo_rmse}
    fields = {
        "direct_coarse": coarse_query,
        "constant_signed_offset": coarse_query + fixed_offset,
        "global_signed_gp": coarse_query + all_field.predict(shapes),
        "slot_signed_gp": coarse_query + local_field.predict(shapes),
    }
    predictions = {name: objectives(data, tasks) for name, data in fields.items()}
    predictions["scalar_gp"] = (np.column_stack(scalar_columns), None)
    metadata = {
        "schema": "iga.shape.paired_forecast.v1", "split": split,
        "train_geometry_count": len(train_shapes), "geometry_groups": groups.tolist(),
        "tasks": list(tasks), "task_pressures": {key: a.tolist() for key, a in tasks.items()},
        "methods": {
            name: {
                "predicted_peak_mpa": peak.tolist(),
                "predicted_slots": slots.tolist() if slots is not None else None,
            } for name, (peak, slots) in predictions.items()
        },
        "chosen_kernels": {"global_signed_gp": all_field.kernel_summary(),
                           "slot_signed_gp": local_field.kernel_summary(),
                           "scalar_gp": scalar_settings},
        "training_slot_discrepancy_rms_variation_mpa": (
            np.sqrt(np.mean((residual-fixed_offset)**2, axis=(0, 2, 3, 4))).tolist()
        ),
    }
    geometry = {name: array for name, array in query.items() if name != "stress_modes_mpa"}
    return metadata, geometry, fields


def score_forecast(metadata, geometry, fields, query_fine):
    fine = read_field_archive(query_fine)
    if any(not np.array_equal(fine[name], data) for name, data in geometry.items()):
        raise ValueError("The withheld fine labels do not match the forecast archive.")
    ids = fine["geometry_id"]
    tasks = {name: np.asarray(metadata["task_pressures"][name]) for name in metadata["tasks"]}
    truth, slot_truth = objectives(fine["stress_modes_mpa"], tasks)
    groups = np.asarray(metadata["geometry_groups"])
    methods = {}
    for name, forecast in metadata["methods"].items():
        peak = np.asarray(forecast["predicted_peak_mpa"])
        slot_values = forecast["predicted_slots"]
        slots = np.asarray(slot_values) if slot_values is not None else None
        if name in fields:
            from_fields = objectives(fields[name], tasks)[0]
            if not np.allclose(peak, from_fields, rtol=1.e-12, atol=1.e-10):
                raise ValueError("The stored peak disagrees with its frozen signed field.")
        methods[name] = {
            **forecast,
            "metrics": {task: prediction_metrics(peak[:, i], truth[:, i],
                                                 slots[:, i] if slots is not None else None,
                                                 slot_truth[:, i], groups, ids)
                        for i, task in enumerate(tasks)},
        }
        if name in fields:
            error = fields[name] - fine["stress_modes_mpa"]
            methods[name]["stress_component_rmse_by_slot_mpa"] = (
                np.sqrt(np.mean(error**2, axis=(0, 2, 3, 4))).tolist()
            )
    return {
        **metadata,
        "schema": "iga.shape.paired_prediction.v1", "query_geometry_ids": ids.tolist(),
        "reference_peak_12_mm_mpa": truth.tolist(), "reference_governing_slot": slot_truth.tolist(),
        "methods": methods,
    }


def predict_paired(training_coarse, training_fine, query_coarse, query_fine, plan, split):
    forecast = fit_forecast(training_coarse, training_fine, query_coarse, plan, split)
    return score_forecast(*forecast, query_fine)


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def save_forecast(training_coarse, training_fine, query_coarse, plan_path, split, output):
    plan = json.loads(plan_path.read_bytes())
    metadata, geometry, fields = fit_forecast(training_coarse, training_fine, query_coarse, plan, split)
    arrays = output.with_name(f"{output.stem}_fields.npz")
    if output.exists() or arrays.exists():
        raise FileExistsError("Choose a new path for the pre-evaluation forecast.")
    np.savez_compressed(arrays, **geometry, **fields)
    metadata.update(fields_file=arrays.name, field_methods=list(fields),
                    field_archive_sha256=digest(arrays),
                    input_sha256={p.name: digest(p)
                                  for p in (training_coarse, training_fine, query_coarse, plan_path)},
                    forecast_source_sha256=digest(__file__))
    write_json(output, metadata)
    return metadata


def read_and_score(forecast_path, query_fine):
    metadata = json.loads(forecast_path.read_bytes())
    arrays = forecast_path.with_name(metadata["fields_file"])
    if digest(arrays) != metadata["field_archive_sha256"]:
        raise ValueError("The committed forecast field archive has changed.")
    with np.load(arrays, allow_pickle=False) as archive:
        fields = {name: archive[name] for name in metadata["field_methods"]}
        geometry = {name: archive[name] for name in archive.files if name not in fields}
    return score_forecast(metadata, geometry, fields, query_fine)
