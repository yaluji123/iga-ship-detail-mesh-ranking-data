"""Promote and nominate bracket shapes using signed peak changes on two grids."""

from functools import partial

import numpy as np
import torch

from .neural_field import tensor
from .regional_verification import RegionalAcquisition
from .signed_load_transfer import regional_peaks


class DualGridSignedAcquisition(RegionalAcquisition):
    """Compare predicted peaks with the same start, using one live verification grid.

    The 9 mm start peak is measured. The absolute 8 mm start peak and all other
    8 mm quantities used here are predictions from the joint signed model.
    The search's existing 9 mm finalist acceptance criterion still applies.
    """

    def __init__(self, posterior, coarse_model, loads, verified, fine_x, coarse_signed, fine_signed, seed,
                 *, conditioner, region_sizes, dual_grid, support9, support8, draws):
        if np.asarray(loads).shape != (1, 2) or posterior.mesh_reference_peaks is not None:
            raise ValueError("Use one fixed bracket load and a single live 9 mm verification grid.")
        self.conditioner = conditioner
        self.region_sizes = region_sizes
        self.form = (2, sum(region_sizes), 3)
        self.dual_grid = dual_grid
        self.supports = (support9, support8)
        self.signed_draws = draws
        self.signed_seed = seed + 26919
        self.load_coefficients = tuple(tuple(row) for row in loads)
        self.fixed_load = tensor(self.load_coefficients)
        self.observed_start_peak = float(verified)
        with torch.no_grad():
            start_x = tensor(np.asarray(fine_x[:1]))
            start_c = self._as_fields(coarse_signed[:1])
            start_f = self._as_fields(fine_signed[:1])
            means = conditioner.predict(start_x, start_c, fine=start_f)
            peaks = self._mesh_peaks(means, start_x, start_c, draws=False)
            self.start_prediction_mpa = peaks[0]
        super().__init__(posterior, coarse_model, loads, verified, fine_x, coarse_signed, fine_signed, seed)

    def _as_fields(self, rows):
        values = tensor(np.asarray(rows))
        expected = (len(values), *self.form)
        if values.shape == (len(values), 2, self.form[1] * 3):
            values = values.reshape(expected)
        if values.shape != expected:
            raise ValueError("Use both signed load basis fields on the standard bracket probes.")
        return values

    def _mesh_peaks(self, fields, x, c, *, draws):
        expected = (len(x), *self.form)
        if draws:
            expected = (self.signed_draws, *expected)
        if len(fields) != 3 or any(z.shape != expected for z in fields):
            raise ValueError("The joint conditioner must return aligned F, R9 and R8 signed fields.")
        peaks = []
        support_inputs = self.conditioner.base.inputs(x, c) if any(s is not None for s in self.supports) else None
        for field, support in zip(fields[1:], self.supports, strict=True):
            sites = regional_peaks(field, self.fixed_load, self.region_sizes)
            if support is not None:
                gaps = support.predict(support_inputs, self.load_coefficients)["matern"]
                if gaps.shape != (len(x), 1, len(self.region_sizes)):
                    raise ValueError("Dense-support corrections must align with the physical probe regions.")
                sites = sites + gaps
            peaks.append(sites.amax(dim=(-2, -1)))
        values = torch.stack(peaks, dim=-1)
        if not torch.isfinite(values).all():
            raise ValueError("The signed predictor produced nonfinite grid peaks.")
        return values

    def predicted_peak_draws(self, x, coarse, fine=None):
        """Put the worse predicted change on the measured 9 mm start's MPa scale."""
        x = tensor(np.asarray(x))
        c = self._as_fields(coarse)
        f = None if fine is None else self._as_fields(fine)
        fields = self.conditioner.sample(x, c, fine=f, draws=self.signed_draws, seed=self.signed_seed)
        changes = self._mesh_peaks(fields, x, c, draws=True) - self.start_prediction_mpa
        change = changes.amax(dim=-1) if self.dual_grid else changes[..., 0]
        return self.observed_start_peak + change

    def finalists(self, x, coarse, fine, verified):
        with torch.no_grad():
            values = self.predicted_peak_draws(x, coarse, fine)
        return (verified - values).clamp_min(0.).mean(dim=0).numpy(), values.mean(dim=0).numpy()

    def scores(self, candidates, measured=None):
        if measured is None:
            return super().scores(candidates)
        with torch.no_grad():
            values = self.predicted_peak_draws(candidates, measured)
        return (self.incumbent - values).clamp_min(0.).mean(dim=0).numpy(), values.mean(dim=0).numpy()


def make_dual_grid_acquisition(conditioner, region_sizes, *, dual_grid, support9=None, support8=None, draws=128):
    """Build the learned-search callback. The single-grid arm shares the joint model."""
    sizes = tuple(region_sizes)
    if not sizes or any(not isinstance(size, (int, np.integer)) or size <= 0 for size in sizes):
        raise ValueError("Supply the positive standard probe count of each physical region.")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Use a positive integer number of joint draws.")
    return partial(DualGridSignedAcquisition, conditioner=conditioner, region_sizes=sizes, dual_grid=dual_grid,
                   support9=support9, support8=support8, draws=draws)
