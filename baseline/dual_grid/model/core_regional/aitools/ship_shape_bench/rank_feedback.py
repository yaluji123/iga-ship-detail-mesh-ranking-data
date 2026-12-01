"""Prequential reliability updates for two forecasts of fine ordering."""

from math import log

import numpy as np
from scipy.special import expit


ORDER_MARGIN_MPA = 1.
LOG_ODDS_LIMIT = log(19.)


class RankFeedback:
    """Track relative credibility of corrected and coarse differences."""

    def __init__(self, adaptive):
        self.adaptive = adaptive
        self.log_odds = 0.

    @property
    def corrected_weight(self):
        return float(expit(self.log_odds))

    def observe(self, fine_gain, corrected_probability, coarse_probability):
        if not self.adaptive or abs(fine_gain) < ORDER_MARGIN_MPA:
            return False
        probabilities = np.asarray([corrected_probability, coarse_probability])
        likelihood = probabilities if fine_gain > 0. else 1. - probabilities
        corrected, coarse = np.clip(likelihood, .02, .98)
        # Temper updates because several comparisons can share the same incumbent.
        self.log_odds = float(np.clip(self.log_odds + .5 * log(corrected / coarse),
                                      -LOG_ODDS_LIMIT, LOG_ODDS_LIMIT))
        return True
