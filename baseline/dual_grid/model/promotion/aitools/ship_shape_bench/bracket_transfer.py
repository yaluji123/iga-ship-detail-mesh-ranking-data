"""Local signed stress transfer between the two bracket IGA meshes."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..iga_hatch_opt.operator import DTYPE
from .bracket_geometry import BOUNDS, BOTTOM_ELEVATION, DRAFT, HEIGHT, LENGTH, LOWER_LEVEL, UPPER_LEVEL, WEB_WIDTH, _QUADRATIC


def _side(y):
    a, b, c = _QUADRATIC
    q = y / HEIGHT
    return a + WEB_WIDTH + q * (b + c * q), (b + 2. * c * q) / HEIGHT


def _controls(x):
    setback = x.new_tensor(BOUNDS[:2, 0]) + (x[:, :2] + 1.) * x.new_tensor(np.diff(BOUNDS[:2], axis=1).ravel() / 2.)
    level = x.new_tensor([LOWER_LEVEL, UPPER_LEVEL])
    direction = x.new_tensor([1., -1.])
    x_end = _side(level)[0] + setback
    start_y = level + direction * setback
    for _ in range(5):
        x_start, slope = _side(start_y)
        arc = (1. + slope.square()).sqrt()
        factor = arc + direction * slope
        residual = x_start + direction * (start_y - level) / factor - x_end
        derivative = direction * arc - (start_y - level) * (2. * _QUADRATIC[2] / HEIGHT**2) / (arc * factor)
        start_y = start_y - residual / derivative
    x_start, slope = _side(start_y)
    level = level.expand_as(start_y)
    x_joint = x_start + slope * (level - start_y)
    start = torch.stack((x_start, start_y), dim=-1)
    joint = torch.stack((x_joint, level), dim=-1)
    end = torch.stack((x_end, level), dim=-1)
    radius = direction * (start_y - level) / (1. + direction * slope / (1. + slope.square()).sqrt())
    centre = torch.stack((x_end, level + direction * radius), dim=-1)
    cosine = ((start - centre) * (end - centre)).sum(dim=-1) / radius.square()
    ratio = x.new_tensor(BOUNDS[2:, 0]) + (1. + x[:, 2:]) * x.new_tensor(np.diff(BOUNDS[2:], axis=1).ravel() / 2.)
    weight = ((1. + cosine.clamp(-1., 1.)) / 2.).sqrt() * ratio
    return start, joint, end, weight


def bracket_probes(x, count):
    """Match the standard solver's probe positions and preserve their shape gradients."""
    start, joint, end, weight = _controls(x)
    t = (torch.arange(count, dtype=x.dtype, device=x.device) + .5) / count
    control = torch.stack((start, joint, end), dim=-2)
    rational = torch.stack((torch.ones_like(weight), weight, torch.ones_like(weight)), dim=-1)
    basis = rational[..., None, :] * torch.stack(((1. - t).square(), 2. * t * (1. - t), t.square()), dim=-1)
    tangent = rational[..., None, :] * torch.stack((-2. * (1. - t), 2. * (1. - 2. * t), 2. * t), dim=-1)
    denom = basis.sum(dim=-1, keepdim=True)
    points = (basis @ control) / denom
    velocity = ((tangent @ control) - tangent.sum(dim=-1, keepdim=True) * points) / denom
    tangent_unit = F.normalize(velocity, dim=-1)
    sign = x.new_tensor([1., -1.])
    normal = torch.stack((tangent_unit[..., 1], -tangent_unit[..., 0]), dim=-1) * sign[None, :, None, None]
    distances = x.new_tensor([12., 30., 60.])
    y = start[..., 1, None] + sign[:, None] * distances
    side = torch.stack((_side(y)[0] - 12., y), dim=-1)
    platform = end[..., None, :] + torch.stack((distances.expand(2, -1), -12. * sign[:, None].expand(-1, 3)), dim=-1)
    return torch.cat((points + 12. * normal, points + 35. * normal, side, platform), dim=-2).reshape(len(x), -1, 2)


def _axis_index(coordinate, limits, spacing):
    """Continuous span index with the exact counts on each uniform axis piece."""
    cut = coordinate.new_tensor(limits)
    steps = ((cut[1:] - cut[:-1]) / spacing).ceil()
    lengths = cut[1:] - cut[:-1]
    pieces = ((coordinate[..., None] - cut[:-1]) / lengths).clamp(0., 1.)
    return (pieces * steps).sum(dim=-1)


def knot_features(probes, spacing):
    i = _axis_index(probes[..., 0], (0., LENGTH), spacing)
    j = _axis_index(probes[..., 1], (0., LOWER_LEVEL, UPPER_LEVEL, DRAFT - BOTTOM_ELEVATION, HEIGHT), spacing)
    angles = 2. * torch.pi * torch.stack((i, j), dim=-1)
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class BracketStressTransfer(nn.Module):
    """Learn a bounded, load-shared local filter instead of discarding the measured coarse trace."""

    def __init__(self, count, coarse_spacing, fine_spacing):
        super().__init__()
        self.count, self.coarse_spacing, self.fine_spacing = count, coarse_spacing, fine_spacing
        arc = (np.arange(count) + .5) / count
        toe = np.array([0., .375, 1.])
        stations = [arc, arc, toe, toe] * 2
        sizes = [len(t) for t in stations]
        paths = F.one_hot(torch.repeat_interleave(torch.arange(8), torch.tensor(sizes)), num_classes=8)
        self.register_buffer("paths", paths.to(dtype=DTYPE))
        self.register_buffer("stations", torch.as_tensor(np.concatenate(stations), dtype=DTYPE)[:, None])
        previous, following, weight = [], [], []
        start = 0
        for t in stations:
            p = start + np.arange(len(t))
            prev, nxt = p.copy(), p.copy()
            prev[1:-1], nxt[1:-1] = p[:-2], p[2:]
            w = np.full(len(t), .5)
            w[1:-1] = (t[2:] - t[1:-1]) / (t[2:] - t[:-2])
            previous.extend(prev)
            following.extend(nxt)
            weight.extend(w)
            start += len(t)
        self.register_buffer("previous", torch.tensor(previous))
        self.register_buffer("following", torch.tensor(following))
        self.register_buffer("weight", torch.tensor(weight, dtype=DTYPE)[:, None])
        self.network = nn.Sequential(nn.Linear(23, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(),
                                     nn.Linear(16, 2)).to(dtype=DTYPE)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def inputs(self, x):
        p = bracket_probes(x, self.count)
        return torch.cat((x[:, None, :].expand(-1, p.shape[1], -1),
                          p / x.new_tensor([LENGTH, HEIGHT]),
                          self.paths.expand(len(x), -1, -1),
                          self.stations.expand(len(x), -1, -1),
                          knot_features(p, self.coarse_spacing), knot_features(p, self.fine_spacing)), dim=-1)

    def correction(self, features, coarse):
        gains = (.35 * self.network(features).tanh()).unbind(dim=-1)
        values = coarse.reshape(*coarse.shape[:-1], -1, 3)
        dims = (len(features),) + (1,) * (values.ndim - 3) + (features.shape[1], 1)
        a, b = (k.reshape(dims) for k in gains)
        contrast = (self.weight * (values[..., self.previous, :] - values)
                    + (1. - self.weight) * (values[..., self.following, :] - values))
        return (a * values + b * contrast).reshape_as(coarse)

    def forward(self, x, coarse):
        return self.correction(self.inputs(x), coarse)
