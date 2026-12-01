"""Differentiable, signed two-grid peak forecasts before the coarse IGA solve."""
import numpy as np
import torch

from .dense_support import RATIOS
from .kernel_coarse import _matern52
from .signed_load_transfer import regional_peaks


def _tensor(value):
    return torch.as_tensor(value, dtype=torch.float64, device="cpu")


class _KrigingMean:
    """Torch view of the fitted ordinary Matérn-5/2 constant-trend mean."""

    def __init__(self, fit):
        if fit.kernel.global_weight != 1.0:
            raise ValueError("Use the globally supported Matérn model from the common archive.")
        self.sites = _tensor(fit.values).reshape(len(fit.values), -1)
        self.weights = _tensor(fit.coefficients)
        self.centre = _tensor(fit.centre)
        self.length = fit.kernel.length
        self.output_shape = fit.output_shape

    def __call__(self, inputs):
        cross = _matern52(inputs.reshape(len(inputs), -1), self.sites, self.length)
        return (self.centre + cross @ self.weights).reshape(len(inputs), *self.output_shape)


class DifferentiableDualPrediction:
    """Return R9 and R8 native-peak estimates for matched coarse-field draws.

    Each path uses its own predicted coarse field. The fitted residual model
    contributes a joint F-induced R9/R8 term and correlated verification
    innovations. Its same residual noise bank is reused across candidates by
    common random numbers, including candidates evaluated in separate calls.
    This is a smooth comparison approximation to the marginal forecasts,
    rather than an estimate of the physical residual correlation across shapes.
    """

    def __init__(self, conditioner, support9, support8, region_sizes):
        self.conditioner = conditioner
        self.region_sizes = tuple(region_sizes)
        if not self.region_sizes or any(not isinstance(s, (int, np.integer)) or s < 1 for s in self.region_sizes):
            raise ValueError("Each region must have a positive standard probe count.")
        self._form = (2, sum(self.region_sizes), 3)
        if (conditioner.error.secondary_coords is None
                or conditioner.error.fine_coords.centre.shape != self._form):
            raise ValueError("Use a fitted F/R9/R8 conditioner on the specified standard probes.")
        self._signed_kernel = _KrigingMean(conditioner.models) if conditioner.method == "kernel" else None
        self._supports = tuple(
            self._support_model(support) for support in (support9, support8)
        )

    def _support_model(self, support):
        if support is None:
            return None
        if support.gaps.shape[1:] != (len(RATIOS), len(self.region_sizes)):
            raise ValueError("Dense-support labels must align with the ratio table and physical regions.")
        return _KrigingMean(support.kernel)

    def _support_gaps(self, inputs, load):
        if all(model is None for model in self._supports):
            return None, None
        hydro, device = load[0].tolist()
        if hydro <= 0 or not RATIOS[0] <= device / hydro <= RATIOS[-1]:
            raise ValueError("Dense support requires positive hydro load and a ratio within the archived range.")
        ratio = device / hydro
        upper = int(np.searchsorted(RATIOS, ratio, side="right").clip(1, len(RATIOS) - 1))
        lower = upper - 1
        weight = float((ratio - RATIOS[lower]) / (RATIOS[upper] - RATIOS[lower]))
        gaps = []
        for model in self._supports:
            if model is None:
                gaps.append(None)
                continue
            bank = model(inputs).reshape(len(inputs), len(RATIOS), len(self.region_sizes)).clamp_min(0.0)
            gaps.append(hydro * ((1.0 - weight) * bank[:, lower] + weight * bank[:, upper]))
        return tuple(gaps)

    def peak_draws(self, x, coarse, loads, *, seed):
        """Map [candidate, draw, basis load, probe, component] to [candidate, draw, grid]."""
        x, coarse, load = _tensor(x), _tensor(coarse), _tensor(loads)
        if load.shape == (2,):
            load = load[None]
        if (x.ndim != 2 or x.shape[1] != 4 or coarse.ndim != 5
                or coarse.shape[0] != len(x) or coarse.shape[2:] != self._form
                or not len(x) or not coarse.shape[1] or load.shape != (1, 2)):
            raise ValueError("Supply bracket coordinates, matched coarse draws and a single two-basis load.")
        if any(not torch.isfinite(value).all() for value in (x, coarse, load)):
            raise ValueError("Brackets, coarse draws and loads must be finite.")
        n, draws = coarse.shape[:2]
        flat_x = x.repeat_interleave(draws, dim=0)
        flat_c = coarse.reshape(n * draws, *self._form)
        base = self.conditioner.base
        features = base.inputs(flat_x, flat_c)
        if self._signed_kernel is None:
            means = base.predict_networks(flat_x, flat_c, self.conditioner.models).mean(dim=0)
        else:
            means = base.reconstruction(flat_c, self._signed_kernel(features))

        # A zero-centred prototype obtains only the residual terms. The same
        # noise draw is paired with path d regardless of the candidate batch.
        zero = flat_c.new_zeros((1, *self._form))
        _, residual9, residual8 = self.conditioner.error.sample(
            zero, zero, base_secondary=zero, draws=draws, seed=seed,
        )
        peaks = []
        for level, (residual, support) in enumerate(
                zip((residual9, residual8), self._support_gaps(features, load), strict=True), start=1):
            fields = means[:, level].reshape(n, draws, *self._form) + residual[:, 0]
            sites = regional_peaks(fields, load, self.region_sizes).squeeze(-2)
            if support is not None:
                sites = sites + support.reshape(n, draws, len(self.region_sizes))
            peaks.append(sites.amax(dim=-1))
        return torch.stack(peaks, dim=-1)
