"""Exact reuse of the fixed exterior during multi-slot deck analysis."""

import numpy as np
from scipy import sparse


class CondensedGraph:
    """Keep both edited windows in the Schur block and recover all exterior stresses."""

    def __init__(self, fixed, stencil, offset, edited, witness, rhs,
                 backend, graph_solver, column_exterior):
        self.fixed = fixed
        self.fixed_diagonal = fixed.diagonal()
        self.backend = backend
        self.offset = offset
        self.edited = edited
        self.active = edited + offset
        self.load = rhs.copy()
        self.full_stencil = stencil
        rows, cols = stencil.nonzero()
        if not np.isin(rows, edited).all() or not np.isin(cols, edited).all():
            raise ArithmeticError("The change stencil leaves the retained edited windows.")
        support = fixed + sparse.block_diag((sparse.csr_matrix((offset, offset)), witness), format="csr")
        diagonal = support.diagonal()
        missing = diagonal == 0.0
        if missing.any():
            pattern = support.copy()
            pattern.eliminate_zeros()
            if (pattern[missing, :].nnz or pattern[:, missing].nnz or np.any(rhs[missing])):
                raise ArithmeticError("The reference has a supported zero diagonal.")
            support = support + sparse.diags(missing.astype(float))
        self.exterior_void_at_probes = missing[offset:].copy()
        self.exterior_void_at_probes[edited] = False
        self.cache_method = "exported_exterior_schur"
        self.export_rejection = None
        try:
            self.exterior = backend.ExteriorSchur(support, self.active)
        except ValueError as error:
            if not str(error).startswith("Exported Schur action mismatch"):
                raise
            self.export_rejection = str(error)
            self.exterior = column_exterior(support, self.active, backend)
            self.cache_method = "factored_exterior_columns"
        try:
            self.local_stencil = backend.canonical(stencil[edited, :][:, edited])
            self.keys = backend.positions(self.local_stencil)[1]
            a, e = self.exterior.a, self.exterior.e
            fixed_local = fixed[a, :][:, a] + self.exterior.update
            self.local_solver = graph_solver(fixed_local, self.local_stencil, 0, backend, signed_diagonal=True)
            self.exterior_solution = self.exterior.exterior_solve(rhs[e])
            self.reduced_load = rhs[a] - self.exterior.C @ self.exterior_solution
        except BaseException:
            self.exterior.factors.close()
            raise

    def close(self):
        self.local_solver.close()
        self.exterior.factors.close()

    def solve(self, local, load, stress):
        if (not np.array_equal(self.load, load)
                or not np.array_equal(local.indptr, self.full_stencil.indptr)
                or not np.array_equal(local.indices, self.full_stencil.indices)):
            raise ValueError("A condensed solve must retain the configured load and change graph.")
        if stress[:, self.exterior_void_at_probes].nnz:
            raise ArithmeticError("An exterior void coefficient has stress support.")
        ext = self.exterior
        trial = self.backend.align(local[self.edited, :][:, self.edited], self.local_stencil, self.keys)
        self.local_solver.solve(trial, self.reduced_load, stress[:, self.edited])
        inside = self.local_solver.solution
        outside = self.exterior_solution - ext.exterior_solve(ext.B @ inside)
        state = np.empty_like(load)
        state[ext.a] = inside
        state[ext.e] = outside
        diagonal = self.fixed_diagonal.copy()
        diagonal[ext.a] += trial.diagonal()
        scale = np.ones_like(diagonal)
        np.divide(1.0, np.sqrt(np.abs(diagonal)), out=scale, where=diagonal != 0.0)
        assembled = self.fixed @ state
        assembled[ext.a] += trial @ inside
        rel = np.linalg.norm(scale[:, None]*(assembled-load), axis=0)
        rel /= np.maximum(np.linalg.norm(scale[:, None]*load, axis=0), np.finfo(float).tiny)
        residual = float(rel.max())
        if not 0.0 <= residual <= 1.0e-8:
            raise ArithmeticError(f"Condensed full-equation residual {residual:.3g}.")
        self.state_residuals = rel
        return stress @ state[self.offset:], residual

def compare_deck_engines(source, spacing, *, spans=3, design_slots=None):
    """Reproduce the three fixed full/condensed witness geometries."""
    from time import perf_counter

    from .deck import DeckOracle, two_opening_layout
    from .study import cases_for, pilot_points, summarize_state

    start = perf_counter()
    spans, design_slots = two_opening_layout(spans, design_slots)
    layout = {"spans": spans, "design_slots": design_slots}
    points = pilot_points()[[0, 1, 8]]
    with DeckOracle(source, spacing, **layout) as oracle:
        cases = cases_for(oracle)
        full = [oracle.evaluate(shape) for shape in points]
        preparation = oracle.preparation_seconds
        full_count = len(oracle.order)
    print("Full witness complete", preparation, [item.seconds for item in full], flush=True)
    with DeckOracle(source, spacing, engine="condensed", **layout) as oracle:
        print("Condensed preparation", oracle.preparation_seconds, oracle.factor.cache_method, flush=True)
        if not np.array_equal(cases, cases_for(oracle)):
            raise ArithmeticError("The engines use different physical pressure intervals.")
        checks = []
        for truth, shape in zip(full, points, strict=True):
            calculated = oracle.evaluate(shape)
            difference = float(np.max(np.abs(calculated.modes - truth.modes)))
            if difference > 2.0e-6 or not np.array_equal(calculated.stations_mm, truth.stations_mm):
                raise ArithmeticError("Condensation does not reproduce the complete signed stress field.")
            checks.append(dict(complete_seconds=truth.seconds, max_signed_difference_mpa=difference,
                               **summarize_state(calculated, cases, oracle.centres)))
            print("Checked retained response", calculated.seconds, difference, flush=True)
        return {
            "schema": "iga.shape.condensed_comparison.v1", "status": "verified_complete",
            "engine": oracle.factor.cache_method, "spacing_mm": spacing,
            "spans": spans, "design_slots": list(design_slots),
            "full_equations": full_count, "active_equations": len(oracle.factor.active),
            "separator_width": len(oracle.factor.exterior.gamma), "full_preparation_seconds": preparation,
            "condensed_preparation_seconds": oracle.preparation_seconds,
            "export_rejection": oracle.factor.export_rejection,
            "comparisons": checks, "wall_seconds": perf_counter()-start,
        }
