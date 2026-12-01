"""Use the joint signed verification predictor to propose unsolved coarse shapes."""

from functools import partial

import torch

from .dual_grid_acquisition import DualGridSignedAcquisition, make_dual_grid_acquisition


class DualGridCoarseAcquisition(DualGridSignedAcquisition):
    """Reuse the regional coarse posterior, reserve gate and continuous search."""

    def __init__(self, *args, prediction, **kwargs):
        self.proposal_prediction = prediction
        super().__init__(*args, **kwargs)
        modes = self.coarse_model.field.physical_modes
        self.signed_coarse_modes = modes.reshape(len(modes), -1)

    def _coarse_paths(self, x, measured):
        count = len(self.coarse_samples)
        if measured is None:
            field, sd = self.coarse_model.predict(x)
            noise = (sd[:, None, :] * self.coarse_samples) @ self.signed_coarse_modes
            c = field[:, None] + noise.reshape(len(x), count, *field.shape[1:])
        else:
            c = measured[:, None].expand(-1, count, *measured.shape[1:])
        return c.reshape(len(x), count, *self.form)

    def _distribution(self, x, measured=None):
        c = self._coarse_paths(x, measured)
        peaks = self.proposal_prediction.peak_draws(x, c, self.fixed_load, seed=self.signed_seed)
        if peaks.shape != (*c.shape[:2], 2) or not torch.isfinite(peaks).all():
            raise ValueError("Expected a finite R9 and R8 peak for each shape and coarse draw.")
        changes = peaks - self.start_prediction_mpa
        change = changes.amax(dim=-1) if self.dual_grid else changes[..., 0]
        verification = self.observed_start_peak + change
        combined = self.loads @ c.flatten(start_dim=-2)
        coarse_peak = self.rank.coarse_peak(self.rank.sites(combined))
        return verification, coarse_peak


def make_dual_coarse_acquisition(conditioner, region_sizes, *, dual_grid, support9=None, support8=None, draws=128,
                                 coarse_with_joint_predictor=False, prediction=None):
    """Build a paired control or activate joint predictions for coarse candidate search."""
    base = make_dual_grid_acquisition(conditioner, region_sizes, dual_grid=dual_grid,
                                     support9=support9, support8=support8, draws=draws)
    if not coarse_with_joint_predictor:
        return base
    if prediction is None:
        raise ValueError("Supply the differentiable joint prediction interface.")
    return partial(DualGridCoarseAcquisition, prediction=prediction, **base.keywords)
