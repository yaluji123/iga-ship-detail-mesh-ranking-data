"""Matched verification labels and a scalar Kriging control for a two-mesh objective."""

import numpy as np

from .target_surrogate import TargetRanking


class MeshPair:
    """A second verification view of the same archived contours and common starts."""

    def __init__(self, data, regional, label_hash, benchmark, *, competitive=False):
        starts = np.asarray(list(dict.fromkeys(tuple(benchmark.feasible_start(t)) for t in benchmark.tasks)))
        shape = (len(starts), *regional["target_region_MPa"].shape[1:])
        grids = np.asarray(data["grids_mm"])
        if (str(data["regional_sha256"]) != label_hash
                or any(not np.array_equal(data[k], regional[k]) for k in ("x", "loads", "names"))
                or grids.shape != (2,) or grids[0] != regional["grids_mm"][-1]
                or not 0. < grids[1] < grids[0] or not np.array_equal(data["starts"], starts)):
            raise ValueError("The paired verification labels do not match the training geometries, meshes or shared starts.")
        for key, size in (("secondary_region_MPa", regional["target_region_MPa"].shape),
                          ("primary_start_region_MPa", shape), ("secondary_start_region_MPa", shape)):
            field = data[key]
            if field.shape != size or not np.isfinite(field).all() or np.any(field < 0.):
                raise ValueError(f"Invalid stress regions in the paired verification archive: {key}.")
        self.grids = grids
        self.secondary_labels = data["secondary_region_MPa"]
        self.starts = {tuple(x): i for i, x in enumerate(starts)}
        self.primary_start = data["primary_start_region_MPa"]
        self.secondary_start = data["secondary_start_region_MPa"]
        self.references = {}
        if competitive:
            primary = regional["target_region_MPa"].max(axis=-1)
            secondary = self.secondary_labels.max(axis=-1)
            for task in benchmark.tasks:
                if task.limit not in self.references:
                    feasible = np.asarray([benchmark.margin(x, task) >= -1.e-8 for x in data["x"]])
                    if not feasible.any():
                        raise ValueError(f"The paired archive has no feasible geometry at limit {task.limit}.")
                    self.references[task.limit] = np.stack((primary[feasible].min(axis=0),
                                                           secondary[feasible].min(axis=0)))

    def reference(self, start_row, limit):
        if self.references:
            return self.references[limit]
        return np.stack((self.primary_start[start_row].max(axis=-1), self.secondary_start[start_row].max(axis=-1)))

    def start_value(self, column, start, limit):
        row = self.starts[tuple(start)]
        peak = np.array([self.primary_start[row, column].max(), self.secondary_start[row, column].max()])
        reference = self.reference(row, limit)[:, column]
        return float(reference[0] + (peak - reference).max())

    def observed_start(self, column, x, primary):
        """Match the cached secondary solve to the measured primary verification."""
        row = self.starts[tuple(x)]
        if not np.allclose(primary, self.primary_start[row, column], atol=1.e-7, rtol=0.):
            raise ArithmeticError("The measured primary start differs from the paired verification archive.")
        return np.stack((primary, self.secondary_start[row, column]))


class PairedMeshKriging:
    """Fit the same scalar robust objective after the stress regions have been collapsed."""

    def __init__(self, benchmark, target, paired):
        self.paired = paired
        self.models, starts = {}, []
        secondary = paired.secondary_labels.max(axis=-1)
        for task in benchmark.tasks:
            start = tuple(benchmark.feasible_start(task))
            key = start, task.limit if paired.references else None
            if key in self.models:
                continue
            reference = paired.reference(paired.starts[start], task.limit)
            offset = reference[0] - reference[1]
            robust = np.maximum(target["target_peak"], secondary + offset)
            ranking = TargetRanking(benchmark, {**target, "target_peak": robust})
            self.models[key] = ranking
            starts.append((start, task.limit, offset, ranking.records))

        self.records = []
        for column in range(len(target["span_loads"])):
            entries = [{"start":list(start),"limit":limit,"offset_mpa":float(shift[column]),"fit":fits[column]}
                       for start, limit,shift,fits in starts]
            self.records.append({"load_envelope": column, "starts": entries,
                                 "training_pairs": sum(row["fit"]["training_pairs"] for row in entries)})

    def condition(self, column, start, coarse, fine, verified, *, limit=None):
        key = tuple(start)
        row = self.paired.starts[key]
        if abs(verified - self.paired.primary_start[row, column].max()) > 1.e-7:
            raise ArithmeticError("The measured primary start differs from the paired verification archive.")
        value = self.paired.start_value(column,start, limit)
        key = key, limit if self.paired.references else None
        return self.models[key].condition(column,start,coarse,fine,value)
