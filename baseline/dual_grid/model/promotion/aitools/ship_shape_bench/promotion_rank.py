"""Calibrate coarse and predicted fine orderings where they disagree."""

from dataclasses import dataclass

import numpy as np


TOLERANCE = 1.e-8


def disagreement_votes(fine_gap, coarse_gap, predicted_gap):
    fine_gap = np.asarray(fine_gap)
    predicted_gap = np.asarray(predicted_gap)
    coarse_gap = np.asarray(coarse_gap)
    active = ((np.abs(fine_gap) > TOLERANCE) & (np.abs(predicted_gap) > TOLERANCE) &
              (np.abs(coarse_gap) > TOLERANCE) & (coarse_gap * predicted_gap < 0.))
    observed = fine_gap[active]
    strength = np.abs(observed) / (1. + np.abs(observed))
    corrected = predicted_gap[active] * observed > 0.
    return np.array([strength[~corrected].sum(), strength[corrected].sum()]), len(strength)


@dataclass
class RankTrust:
    coarse: float = 1.
    corrected: float = 1.

    @property
    def corrected_weight(self):
        return self.corrected / (self.coarse + self.corrected)

    def add(self, votes, cap):
        evidence = np.asarray(votes)
        total = float(np.sum(votes))
        if total > cap:
            evidence = evidence * (cap / total)
        self.coarse += float(evidence[0])
        self.corrected += float(evidence[1])
        return evidence.tolist()

    def scores(self, measured, predicted):
        def ranks(peaks):
            gaps = peaks[:, None] - peaks[None, :]
            return (gaps > TOLERANCE).sum(axis=1) + .5 * (np.abs(gaps) <= TOLERANCE).sum(axis=1)

        weight = self.corrected_weight
        return (1. - weight) * ranks(np.asarray(measured)) + weight * ranks(np.asarray(predicted))
