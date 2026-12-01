"""Local profile reconstruction inside the verification-grid shape acquisition."""

from dataclasses import dataclass

import numpy as np
import torch

from .neural_field import squared_equivalent, tensor
from .regional_verification import (
    RegionalDraws, RegionalRanking, RegionalState, _linear_fit, _update, conditional_fit,
)


PROFILE_REGION = {"bracket": "upper_platform_toe", "hatch_flex": "horizontal_edge"}
PROFILE_MODES = 3


class ProfileLabels:
    def __init__(self, profile, regional, label_hash, benchmark):
        name = PROFILE_REGION[benchmark.name]
        self.site = tuple(regional["names"]).index(name)
        starts = np.asarray(list(dict.fromkeys(tuple(benchmark.feasible_start(task)) for task in benchmark.tasks)))
        if (str(profile["regional_sha256"]) != label_hash or str(profile["region"]) != name
                or any(not np.array_equal(profile[k], regional[k]) for k in ("x","loads","grids_mm"))
                or not np.array_equal(profile["starts"], starts)):
            raise ValueError("The profile labels do not match the regional archive or the shared starts.")
        stations = profile["stations"]
        if (stations.ndim != 1 or len(stations) < PROFILE_MODES + 1
                or not np.isfinite(stations).all() or np.any(np.diff(stations) <= 0.)):
            raise ValueError("The verification profile needs ordered physical stations.")
        base = regional["target_region_MPa"]
        self.curves = self._read(profile, "stress_profile_MPa", (*base.shape[:2], len(stations)))
        self.start_curves = self._read(profile, "start_profile_MPa", (len(starts), base.shape[1], len(stations)))
        self.start_regions = self._read(profile, "start_region_MPa", (len(starts),*base.shape[1:]))
        self.starts = {tuple(x):i for i, x in enumerate(starts)}
        self.stations = stations

    @staticmethod
    def _read(archive, key, shape):
        value = archive[key]
        if value.shape != shape or not np.isfinite(value).all() or np.any(value < 0.):
            raise ValueError(f"Invalid profile measurement {key}.")
        return tensor(value)


class ProfileBasis:
    """Separate level, spatial modes and the unresolved peak in a single physical region."""

    def __init__(self, curves, site, region_count):
        deviations = curves - curves.mean(dim=-1, keepdim=True)
        self.shape = deviations.mean(dim=0)
        _, _, modes = np.linalg.svd((deviations - self.shape).numpy(), full_matrices=False)
        if len(modes) < PROFILE_MODES:
            raise ValueError("Insufficient profile samples for the retained basis.")
        self.modes = tensor(modes[:PROFILE_MODES].copy())
        self.site = site
        self.region_count = region_count
        self.other = region_count - 1

    def other_regions(self, peaks):
        return torch.cat((peaks[..., :self.site], peaks[..., self.site+1:self.region_count]), dim=-1)

    def encode(self, peaks, profile):
        average = profile.mean(dim=-1, keepdim=True)
        scores = (profile - average - self.shape) @ self.modes.T
        restored = average + self.shape + scores @ self.modes
        gap = peaks[..., self.site:self.site+1] - restored.amax(dim=-1, keepdim=True)
        return torch.cat((self.other_regions(peaks), average, scores, gap), dim=-1)

    def baseline(self, coarse):
        mean = coarse[..., self.site:self.site+1]
        zeros = mean.new_zeros((*mean.shape[:-1], len(self.modes)+1))
        return torch.cat((self.other_regions(coarse), mean, zeros), dim=-1)

    def decode(self, value):
        profile = value[..., self.other:self.other+1] + self.shape + value[..., self.region_count:-1] @ self.modes
        peak = profile.amax(dim=-1, keepdim=True) + value[..., -1:]
        return torch.cat((value[..., :self.site], peak, value[..., self.site:self.other]), dim=-1), profile


class ProfileRanking(RegionalRanking):
    def __init__(self, benchmark, case, archive, regional, features, labels, *, warm_coarse=False):
        self.labels = labels
        self.codecs = []
        super().__init__(benchmark, case, archive, regional, features, warm_coarse=warm_coarse)

    def sites(self, combined):
        peaks = super().sites(combined)
        spot = self.layout[self.labels.site]
        if self.bracket:
            physical = squared_equivalent(combined).clamp_min(1.e-24).sqrt()[..., spot]
        else:
            physical = combined[..., spot].abs()
        # Three corresponding observations supply relative stress levels along the selected path.
        edge = physical.amax(dim=-2)
        selected = edge[..., [0, (edge.shape[-1]-1)//2, edge.shape[-1]-1]]
        contrast = selected - peaks[..., self.labels.site:self.labels.site+1]
        return torch.cat((peaks, contrast), dim=-1)

    def _fit(self, x, close, column, coarse, fine, verification):
        target, = verification
        profile = self.labels.curves[:, column]
        n, width = coarse.shape
        cap = len(self.layout)
        codec = ProfileBasis(profile, self.labels.site, cap)
        self.codecs.append(codec)
        centre = coarse.mean(dim=0)
        scale = coarse.std(dim=0, correction=0).clamp_min(1.)
        design = self.design(x, coarse, centre, scale).numpy()
        delta_f = fine - coarse
        output = torch.cat((delta_f, codec.encode(target, profile)-codec.baseline(coarse)), dim=-1)
        precision, coefficients = _linear_fit(design, output.numpy())

        errors, held_peaks, held_curves = [], [], []
        for i, neighbors in enumerate(close):
            known = ~neighbors
            fitted = ProfileBasis(profile[known], codec.site, cap)
            delta_r = fitted.encode(target[known], profile[known]) - fitted.baseline(coarse[known])
            fit_data = torch.cat((delta_f[known], delta_r), dim=-1).numpy()
            _, w = _linear_fit(design[known], fit_data)
            prediction = tensor(design[i:i+1] @ w)
            regional, local = fitted.decode(fitted.baseline(coarse[i:i+1]) + prediction[:, width:])
            retained = codec.encode(regional, local) - codec.baseline(coarse[i:i+1])
            errors.append((output[i:i+1] - torch.cat((prediction[:,:width], retained), dim=-1)).numpy()[0])
            held_peaks.append(float(regional.max()))
            held_curves.append(local.numpy()[0])
        self.fits.append(conditional_fit(centre, scale, precision, coefficients, np.asarray(errors), width))
        peaks, truth = np.asarray(held_peaks), target.amax(dim=-1).numpy()
        i, j = np.triu_indices(n, 1)
        diff = truth[i] - truth[j]
        significant = np.abs(diff) >= 1.
        gap = codec.encode(target, profile)[:,-1].numpy()
        self.records.append({
            "load_envelope":column, "verification_outputs":cap, "profile_modes":len(codec.modes),
            "profile_observations":len(self.labels.stations),
            "profile_latent_outputs": len(codec.modes)+cap+1,
            "median_absolute_peak_remainder_mpa":float(np.median(abs(gap))),
            "held_region_max_rmse_mpa":float(np.sqrt(np.mean((peaks - truth)**2))),
            "held_profile_rmse_mpa":float(np.sqrt(np.mean((held_curves - profile.numpy())**2))),
            "held_peak_order_errors":int(np.sum(significant & (diff * (peaks[i] - peaks[j]) <= 0.))),
            "held_peak_order_pairs":int(significant.sum()),
            "median_omitted_geometry_count":float(np.median(close.sum(axis=1))),
        })

    def condition(self, column, x, coarse_signed, fine_signed, start_verified, *, limit=None):
        loads, fit = self.loads[column], self.fits[column]
        coarse, fine = (self.sites(loads @ tensor(field)) for field in (coarse_signed, fine_signed))
        codec = self.codecs[column]
        row = self.labels.starts[tuple(x[0])]
        if not np.allclose(start_verified, self.labels.start_regions[row, column].numpy(), atol=1.e-7, rtol=0.):
            raise ArithmeticError("The verified starting stress differs from its archived profile.")
        with torch.no_grad():
            design = self.design(tensor(x), coarse, fit.centre, fit.scale).numpy()
        difference = (fine - coarse).numpy()
        value = codec.encode(tensor(start_verified)[None], self.labels.start_curves[row, column][None])
        delta = (value - codec.baseline(coarse[:1])).numpy()
        wf, pf = _update(fit.precision, fit.fine, design, difference)
        we, pe = _update(fit.precision, fit.innovation, design[:1], delta - difference[:1] @ fit.coupling)
        return ProfileState(self, fit, wf, pf, we, pe, codec=codec)


@dataclass(frozen=True, kw_only=True)
class ProfileState(RegionalState):
    codec: ProfileBasis

    def draws(self, seed, coarse_rank):
        coarse, draws = super().draws(seed, coarse_rank)
        return coarse, ProfileDraws(self, draws.free_weights, draws.rest_weights, draws.coupling)


class ProfileDraws(RegionalDraws):
    def _verification_baseline(self, coarse):
        return self.state.codec.baseline(coarse)

    def _objective(self, field):
        peaks, _ = self.state.codec.decode(field)
        return peaks.amax(dim=-1)
