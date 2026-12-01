"""Learn the part of the edge peak missed by the common stress probes."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from ..iga_shape_opt.paired import matern, tune_kriging
from .multifidelity_data import envelope_peaks
from .neural_field import tensor


class FeatureGap:
    """Ridge posterior in the shape features learned from the signed field."""

    def __init__(self, x, labels, features):
        self.features = features
        design = features(tensor(x)).detach().numpy()
        self.mean = labels.mean(axis=0)
        self.precision = design.T @ design + 2. * np.eye(design.shape[1])
        self.target = design.T @ (labels - self.mean)

    def condition(self, x, observed):
        design = self.features(tensor(x)).detach().numpy()
        precision = self.precision + 4. * (design.T @ design)
        target = self.target + 4. * (design.T @ (observed - self.mean))
        weights = tensor(cho_solve(cho_factor(precision, lower=True), target))
        mean = tensor(self.mean)

        def predict(points):
            return self.features(points) @ weights + mean

        return predict


class KrigingGap:
    def __init__(self, x, labels):
        self.model = tune_kriging(x, labels)

    def condition(self, x, observed):
        x = np.asarray(x)
        mean, _ = self.model.predict(x)
        kernel = matern(cdist(x, x), .50)
        kernel.flat[::len(x) + 1] += 1.e-6
        weights = cho_solve(cho_factor(kernel, lower=True), observed - mean)

        def predict(points):
            values = points.detach().numpy()
            predicted, _ = self.model.predict(values)
            return tensor(predicted + matern(cdist(values, x), .50) @ weights)

        return predict


class SpanGoal:
    def __init__(self, archive, paired, fields, *, kriging=False, learn=True, is_bracket=False):
        if not np.array_equal(archive["span_loads"], paired["span_loads"]):
            raise ValueError("Coarse and fine envelope orders differ.")
        self.loads = archive["span_loads"]
        self.points = int(archive["span_points"])
        self.is_bracket = is_bracket
        self.coarse, self.delta = None, None
        if not learn:
            return
        c = slice(0, int(archive["train_size"]))
        f = slice(0, int(paired["train_size"]))
        regular_c = np.stack([self.peaks(row) for row in archive["stress"][c]])
        regular_pf = np.stack([self.peaks(row) for row in paired["fine"][f]])
        regular_pc = np.stack([self.peaks(row) for row in paired["coarse"][f]])
        coarse = archive["span_peak"][c] - regular_c
        delta = (paired["fine_span_peak"][f] - regular_pf) - (paired["coarse_span_peak"][f] - regular_pc)
        if kriging:
            self.coarse, self.delta = KrigingGap(archive["x"][c], coarse), KrigingGap(paired["x"][f], delta)
        else:
            self.coarse = FeatureGap(archive["x"][c], coarse, fields[0].design)
            self.delta = FeatureGap(paired["x"][f], delta, fields[1].design)

    def column(self, task):
        matches = np.flatnonzero(np.all(self.loads == np.asarray(task.loads), axis=(1, 2)))
        if len(matches) != 1:
            raise ValueError("The interval archive is missing this load envelope.")
        return int(matches[0])

    def observe(self, response):
        regular = self.peaks(response.stress)
        peaks = self.peaks(response.recovered_stress)
        return peaks, np.maximum(0., peaks - regular)

    def peaks(self, stress):
        return envelope_peaks(self.loads, stress, is_bracket=self.is_bracket)

    def condition(self, coarse, fine, column):
        if self.coarse is None:
            return lambda x, measured: x.new_zeros(len(x))
        coarse_model = self.coarse.condition(list(coarse), np.stack(list(coarse.values())))
        delta_model = self.delta.condition(list(fine), np.stack([value - coarse[key] for key, value in fine.items()]))

        def predict(x, measured, *, with_coarse=False):
            c = tensor(np.asarray([coarse[tuple(key)] for key in x.detach().numpy()])) if measured else coarse_model(x)
            f = (c + delta_model(x))[:, column].clamp_min(0.)
            if with_coarse:
                return f, c[:, column].clamp_min(0.)
            return f

        return predict
