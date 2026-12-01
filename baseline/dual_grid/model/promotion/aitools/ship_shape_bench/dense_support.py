"""Learn the unresolved peak above standard probes after native span recovery."""
import numpy as np
import torch
from torch.nn import functional as F

from ..iga_shape_opt.paired import tune_kriging
from .neural_field import tensor
from .signed_load_transfer import FIT_SEEDS, SignedResidualNetwork

# The two replayed fixed mixtures .50 and 1.00 are between training directions.
RATIOS = np.array((.30, .38, .44, .56, .64, .74, .86, .94, 1.06, 1.16, 1.29, 1.45, 1.60))


def native_support_gaps(files, x, standard, sizes):
    """Use signed 9 mm fields at standard and extra span points on each contour."""
    n = sum(sizes)
    support = np.repeat(np.arange(len(sizes)), sizes)
    loads = np.column_stack((np.ones(len(RATIOS)), RATIOS))
    gaps = []
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as z:
            region_id = z["region_id"]
            signed = z["signed_probe_mpa"]
            if (int(z["n_regular"]) != n or int(z["row"]) != i
                    or signed.shape != (2, 3 * len(region_id))
                    or not np.array_equal(z["x"], x[i])
                    or not np.array_equal(region_id[:n], support)
                    or not np.array_equal(signed[:, :3*n].reshape(2, n, 3), standard[i])):
                raise ValueError(f"The dense recovery cannot be aligned with {path.name}")
        xx, yy, xy = (loads @ signed).reshape(len(RATIOS), -1, 3).transpose(2, 0, 1)
        stress = np.sqrt(np.maximum(0., xx*xx - xx*yy + yy*yy + 3.*xy*xy))
        exact = np.stack([stress[:, region_id == j].max(axis=1) for j in range(len(sizes))], axis=-1)
        regular = np.stack([stress[:, :n][:, support == j].max(axis=1) for j in range(len(sizes))], axis=-1)
        gaps.append(exact - regular)
    return np.asarray(gaps)


class DenseSupportCorrection:
    """Estimate a homogeneous, nonnegative hotspot correction for new load mixtures."""

    def __init__(self, inputs, gaps, epochs=180, *, fit_neural=True):
        self.gaps = gaps
        y = gaps.reshape(len(gaps), -1)
        # One common geometry dependence per ratio and region, without testing on replay outcomes.
        self.scale = tensor(np.maximum(y.std(axis=0), 1.))
        self.kernel = tune_kriging(inputs.numpy(), y)
        self.members = []
        labels = tensor(y) / self.scale
        for seed in FIT_SEEDS if fit_neural else ():
            torch.manual_seed(seed)
            net = SignedResidualNetwork(inputs.shape[-1], y.shape[-1]).double()
            with torch.no_grad():
                net.net[-1].bias.fill_(-2.5)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.004)
            for _ in range(epochs):
                estimate = F.softplus(net(inputs))
                loss = F.smooth_l1_loss(estimate, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            self.members.append(net.requires_grad_(False).eval())

    def predict(self, inputs, loads):
        kernel, _ = self.kernel.predict(inputs.numpy())
        values = {
            "median": np.broadcast_to(np.median(self.gaps, axis=0), (len(inputs), *self.gaps.shape[1:])),
            "matern": np.maximum(kernel, 0.).reshape(len(inputs), *self.gaps.shape[1:]),
        }
        if self.members:
            with torch.no_grad():
                net = torch.stack([F.softplus(m(inputs)) * self.scale for m in self.members]).mean(0).numpy()
            values["neural"] = net.reshape(len(inputs), *self.gaps.shape[1:])
        if any(hydro <= 0. or not RATIOS[0] <= device / hydro <= RATIOS[-1] for hydro, device in loads):
            raise ValueError("Dense correction currently supports positive hydro loads within its ratio range.")
        result = {}
        for name, bank in values.items():
            by_shape = [[[
                hydro * np.interp(device / hydro, RATIOS, curve)
                for curve in one.T
            ] for hydro, device in loads] for one in bank]
            result[name] = tensor(by_shape)
        return result
