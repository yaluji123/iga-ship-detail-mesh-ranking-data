"""Run a paired CAD geometry pilot and verify load-basis reconstruction."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.stats import qmc

from .deck import (
    AREA_CAP, GAUGE_WIDTH, LOWER, NOMINAL, START, UPPER, DeckOracle,
    admissible, archive_modules, geometry_metrics, pressure_vertices, stress_profiles,
)


def cases_for(oracle):
    vertices = pressure_vertices(np.diff(oracle.cuts))
    return np.vstack((np.ones(len(oracle.cuts) - 1), vertices))


def summarize_state(state, cases, centres):
    stress = stress_profiles(state.modes, cases)
    peak_by_slot_and_case = stress.max(axis=-1)
    slot = peak_by_slot_and_case.argmax(axis=0)
    column = np.arange(len(cases))
    station = stress[slot, column].argmax(axis=-1)
    return {
        "shape_mm": state.shapes.tolist(),
        "gauge_width_mm": geometry_metrics(state.shapes)[0].tolist(),
        "removed_area_mm2": geometry_metrics(state.shapes)[1].tolist(),
        "peak_by_case_mpa": peak_by_slot_and_case[slot, column].tolist(),
        "peak_by_slot_by_case_mpa": peak_by_slot_and_case.tolist(),
        "governing_slot_index": slot.tolist(),
        "governing_slot_x_mm": centres[slot].tolist(),
        "governing_station": station.tolist(),
        "governing_station_mm": state.stations_mm[slot, station].tolist(),
        "max_basis_residual": float(state.residuals.max()),
        "seconds": state.seconds,
    }


def pilot_points():
    sobol = qmc.Sobol(d=6, scramble=True, seed=811).random_base2(8)
    candidates = LOWER + sobol.reshape(-1, 2, 3) * (UPPER - LOWER)
    candidates = candidates[admissible(candidates).all(axis=1)]
    gauge, area = geometry_metrics(candidates)
    distances = np.minimum((gauge - GAUGE_WIDTH) / 10.0, (AREA_CAP - area) / 1200.0)
    margin = distances.min(axis=1)

    def separated(picks, count):
        data = ((candidates[picks] - LOWER) / (UPPER - LOWER)).reshape(-1, 6)
        chosen = [0]
        for _ in range(count - 1):
            spread = np.linalg.norm(data[:, None, :] - data[chosen][None, :, :], axis=-1).min(axis=1)
            chosen.append(int(np.argmax(spread)))
        return candidates[np.asarray(picks)[chosen]]

    interior = separated(np.flatnonzero(margin > 0.30), 4)
    boundary = separated(np.argsort(margin)[:24], 4)
    small, large = NOMINAL, (72.0, 176.0, 28.0)
    challenges = np.array([[START, START], [small, large], [large, small], [large, large]])
    return np.concatenate((challenges, interior, boundary))


def review_solver(source, spacing):
    start = perf_counter()
    _, mechanics, original, _, _, backend = archive_modules(source)
    baseline = original.make_model(3, spacing)
    with DeckOracle(source, spacing) as current:
        cases = cases_for(current)
        one_slot = current.evaluate((START, NOMINAL))
        reference = mechanics.Response(baseline, backend, "full")
        try:
            reference.observe((START[0], START[2]), need_gradient=False)
            archived = np.asarray(reference.rows[-1]["stress_mpa"])
        finally:
            reference.close()
        baseline_error = np.max(np.abs(stress_profiles(one_slot.modes[0], cases[:1])[0] - archived))
        point = np.array([START, (72., 176., 28.)])
        prediction = current.evaluate(point)
        witness = [0, 1, len(cases) - 1]
        physical_stress = np.einsum("nscb,lb->nscl", prediction.modes, cases[witness])
        numbers = len(current.order)
    with DeckOracle(source, spacing, shifted=False, pressures=cases[witness]) as independent:
        computed = independent.evaluate(point)
        basis_error = np.max(np.abs(physical_stress - computed.modes))
        station_error = np.max(np.abs(prediction.stations_mm - computed.stations_mm))
        residual = max(prediction.residuals.max(), computed.residuals.max())
    if max(baseline_error, basis_error) > 2.0e-6 or station_error > 1.0e-12 or residual > 1.0e-8:
        raise ArithmeticError("The archive or complete independent load verification disagreed.")
    return {
        "schema": "iga.shape.deck_verification.v1",
        "spacing_mm": spacing, "equations": numbers,
        "archived_single_slot_maximum_stress_error_mpa": float(baseline_error),
        "independent_unshifted_maximum_tensor_error_mpa": float(basis_error),
        "maximum_station_difference_mm": float(station_error),
        "maximum_basis_residual": float(residual),
        "pressure_multiplier_checks": cases[witness].tolist(),
        "two_slot_parameters_mm": point.tolist(),
        "wall_seconds": perf_counter() - start,
    }


def evaluate_geometry(solver, shape, index, output, payload):
    """Record the stage and geometry when a declared analysis fails."""
    try:
        return solver.evaluate(shape)
    except (ArithmeticError, RuntimeError, ValueError) as error:
        write_json(output, {**payload, "failed_stage": payload["status"], "status": "analysis_failed",
                            "failed_geometry": int(index), "failed_shape_mm": np.asarray(shape).tolist(),
                            "error": str(error)})
        raise


def run_pilot(source, spacings, geometry_ids, output):
    geometries = pilot_points()[geometry_ids]
    groups = np.repeat(["challenge", "interior", "gauge_or_area_boundary"], 4)[geometry_ids]
    count = len(geometry_ids)
    grids = []
    for spacing in spacings:
        with DeckOracle(source, spacing) as oracle:
            cases = cases_for(oracle)
            header = {
                "spacing_mm": spacing,
                "equations": len(oracle.order),
                "setup_seconds": oracle.preparation_seconds,
                "all_slot_centres_mm": oracle.centres.tolist(),
                "design_slot_indices": list(oracle.design_slots),
                "pressure_cuts_mm": oracle.cuts.tolist(),
                "pressure_multipliers": cases.tolist(),
                "pressure_kpa": (cases * oracle.pressure_scale_kpa).tolist(),
            }
            states = []
            rows = []
            for index, geometry in enumerate(geometries):
                state = evaluate_geometry(oracle, geometry, geometry_ids[index], output,
                                          {"schema": "iga.shape.paired_deck_pilot.v1",
                                           "status": "pilot_analysis", "completed_grids": grids,
                                           "current_spacing_mm": spacing, "current_records": rows})
                states.append(state)
                rows.append({"geometry_id": int(geometry_ids[index]), "sampling_group": groups[index],
                             **summarize_state(state, cases, oracle.centres)})
                print(f"{spacing:g} mm, geometry {index+1}/{count}: {state.seconds:.2f} s",
                      flush=True)
            field_file = output.with_name(f"{output.stem}_{spacing:g}mm.npz")
            np.savez_compressed(field_file, geometry_id=geometry_ids, shape_mm=geometries, pressure_cases=cases,
                                stress_modes_mpa=np.array([s.modes for s in states]),
                                stations_mm=np.array([s.stations_mm for s in states]))
            grids.append({**header, "stress_field_file": field_file.name, "geometries": rows})
    return {"schema": "iga.shape.paired_deck_pilot.v1", "spans": 3,
            "field_axes": ["geometry", "slot", "station", "stress_component", "pressure_basis"],
            "stress_components": ["xx", "dd", "xd"], "stress_sampling": "133 root stations per slot",
            "grids": grids}


def write_json(output, data):
    output = Path(output)
    contents = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                            prefix=f".{output.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(contents)
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
