"""Compare expected improvement and promotion regret under the same forecast."""
from dataclasses import asdict

import numpy as np
import torch

from .neural_field import tensor
from .rank_regret import score_promotions
from .regional_verification import RegionalAcquisition


class FineDrawAcquisition(RegionalAcquisition):
    """Leave coarse proposals unchanged and use 128 common draws for fine choices."""

    def __init__(self, posterior, coarse_model, loads, verified, fine_x, coarse_signed, fine_signed, seed):
        super().__init__(posterior, coarse_model, loads, verified, fine_x, coarse_signed, fine_signed, seed)
        if posterior.mesh_reference_peaks is not None:
            raise ValueError("This fine-promotion comparison uses a single live verification mesh.")
        _, self.promotion_draws = posterior.draws(seed + 531, len(coarse_model.field.modes), exponent=7)
        self.verified_start = verified
        self.promotion_seed = seed
        with torch.no_grad():
            c, f = (self.rank.sites(self.loads @ tensor(v)) for v in (coarse_signed, fine_signed))
            known = self.promotion_draws.verification(tensor(fine_x), c, f)
        self.available = np.minimum(known.numpy(), verified)
        self.available[0] = verified
        self.promotion_diagnostics = None

    def distribution(self, candidates, measured):
        with torch.no_grad():
            sites = self.rank.sites(self.loads @ tensor(measured))
            return self.promotion_draws.joint_fine_and_verification(tensor(candidates), sites)

    def scores(self, candidates, measured=None):
        if measured is None:
            return super().scores(candidates)
        _, values = self.distribution(candidates, measured)
        return (self.incumbent - values).clamp_min(0.).mean(dim=-1).numpy(), values.mean(dim=-1).numpy()


class RegretPromotionAcquisition(FineDrawAcquisition):
    """Use the sampled impact of each candidate's fine results on the return decision."""

    def scores(self, candidates, measured=None):
        if measured is None or len(candidates) == 1:
            return super().scores(candidates, measured)
        f, values = self.distribution(candidates, measured)
        count = len(self.available)
        query = np.minimum(values.numpy(), self.verified_start)
        possible_returns = np.concatenate((self.available, query), axis=0).T
        known_f = np.zeros((count, *f.shape[1:]))
        fine = np.concatenate((known_f, f.numpy()), axis=0).transpose(1, 0, 2)
        can_return = np.arange(len(f) + count) < count
        ranking = score_promotions(fine, possible_returns, can_return, threshold_mpa=1.,
                                   folds=4, max_components=4, ridge=.1, seed=self.promotion_seed)
        # The first entries are already measured at F and therefore cannot be promoted again.
        diagnostics = asdict(ranking)
        diagnostics["already_fine_count"] = count
        self.promotion_diagnostics = diagnostics
        return np.array([r.total_gain_mpa for r in ranking.queries]), values.mean(dim=-1).numpy()
