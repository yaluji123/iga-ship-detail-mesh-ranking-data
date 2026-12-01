"""Calibrate signed fine-to-verification corrections on held-out geometries."""
from dataclasses import dataclass

import numpy as np
import torch

from . import bracket_geometry
from .signed_load_transfer import FIT_SEEDS, FieldCoordinates, SignedLoadTransfer


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _tensor(value):
    return torch.as_tensor(value, dtype=torch.float64, device="cpu")


def _geometry_distances(x):
    stations = np.linspace(0.0, 1.0, 33)
    paths = np.asarray([
        np.concatenate([part.at(stations)[0] for part in bracket_geometry.fillets(bracket_geometry.physical(z))])
        for z in x
    ])
    return np.linalg.norm(paths[:, None] - paths[None, :], axis=-1).max(axis=-1)


def _folds(x, count, buffer_mm, seed):
    if not isinstance(count, (int, np.integer)) or not 4 <= count <= len(x):
        raise ValueError("Use at least four disjoint geometry groups")
    if not np.isfinite(buffer_mm) or buffer_mm < 0:
        raise ValueError("The physical buffer must be finite and nonnegative")
    distance = _geometry_distances(x)
    blocks = np.array_split(np.random.default_rng(seed).permutation(len(x)), count)
    plans = []
    for test in blocks:
        train = np.flatnonzero(~(distance[test] <= buffer_mm).any(axis=0))
        if len(train) < 20:
            raise ValueError("A buffered training fold has fewer than 20 geometries")
        plans.append((train, test))
    return tuple(plans)


def _archive(x, coarse, fine, verification):
    x, coarse, fine, verification = map(_numpy, (x, coarse, fine, verification))
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError("Use four finite normalized bracket coordinates per geometry")
    if (coarse.ndim != 4 or coarse.shape != fine.shape or coarse.shape != verification.shape
            or coarse.shape[:2] != (len(x), 2) or not coarse.shape[-2] or coarse.shape[-1] != 3):
        raise ValueError("Use paired signed arrays [geometry, basis_load, probe, stress_component]")
    if any(not np.isfinite(field).all() for field in (coarse, fine, verification)):
        raise ValueError("Nonfinite archived stress")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Duplicate archive geometry")
    return x, coarse, fine, verification


def _second_grid(secondary, verification):
    if secondary is None:
        return None
    field = _numpy(secondary)
    if field.shape != verification.shape or not np.isfinite(field).all():
        raise ValueError("The second verification grid must have the same geometries and signed probe layout.")
    return field


def _fit_base(x, coarse, fine, verification, method, epochs, seeds, *, secondary=None):
    base = SignedLoadTransfer(x, coarse, fine, verification, secondary=secondary)
    if method == "kernel":
        return base, base.fit_kernel()
    with torch.random.fork_rng(devices=[]):
        nets, _ = base.fit_networks(ranking=method == "neural_rank", epochs=epochs, seeds=seeds)
    return base, nets


def _base_fields(base, models, method, x, coarse):
    x, coarse = _tensor(x), _tensor(coarse)
    if method == "kernel":
        return base.predict_kernel(x, coarse, models)[0]
    return base.predict_networks(x, coarse, models).mean(dim=0)


@dataclass(frozen=True)
class SignedErrorModel:
    """A low-dimensional joint residual distribution for one candidate."""

    fine_coords: FieldCoordinates
    verification_coords: FieldCoordinates
    gain: torch.Tensor
    fine_factor: torch.Tensor
    innovation_factor: torch.Tensor
    secondary_coords: FieldCoordinates | None = None

    @classmethod
    def fit(cls, fine_error, verification_error, *, secondary=None, rank=6, shrinkage=0.35, ridge=0.15):
        fine_error, verification_error = map(_numpy, (fine_error, verification_error))
        secondary = None if secondary is None else _numpy(secondary)
        errors = (fine_error, verification_error) if secondary is None else (fine_error, verification_error, secondary)
        if (fine_error.ndim != 4 or fine_error.shape != verification_error.shape
                or fine_error.shape[1] != 2 or fine_error.shape[-1] != 3 or not fine_error.shape[-2]
                or any(e.shape != fine_error.shape or not np.isfinite(e).all() for e in errors)):
            raise ValueError("Use finite paired signed residual arrays on corresponding probes")
        n = len(fine_error)
        if not isinstance(rank, (int, np.integer)) or not 1 <= rank < n:
            raise ValueError("Residual rank must be smaller than the number of geometries")
        if not np.isfinite([shrinkage, ridge]).all() or not 0 <= shrinkage <= 1 or ridge <= 0:
            raise ValueError("Invalid residual covariance regularization")
        f = FieldCoordinates.fit(fine_error, rank)
        r = FieldCoordinates.fit(verification_error, rank)
        zf = f.encode(_tensor(fine_error)).numpy()
        zr = r.encode(_tensor(verification_error)).numpy()
        coords8 = None if secondary is None else FieldCoordinates.fit(secondary, rank)
        codes = (zf, zr) if coords8 is None else (zf, zr, coords8.encode(_tensor(secondary)).numpy())
        z = np.column_stack(codes)
        z -= z.mean(axis=0)
        empirical = z.T @ z / (n - 1)
        regularized = (1.0 - shrinkage) * empirical + np.diag(
            shrinkage * empirical.diagonal() + ridge * np.maximum(empirical.diagonal(), 1e-6)
        )
        width = zf.shape[1]
        ff, fr = regularized[:width, :width], regularized[:width, width:]
        gain = np.linalg.solve(ff, fr)
        rr = regularized[width:, width:] - fr.T @ gain
        return cls(f, r, _tensor(gain), _tensor(np.linalg.cholesky(ff)),
                   _tensor(np.linalg.cholesky(0.5 * (rr + rr.T))), coords8)

    def _target_fields(self, base_target, base_secondary):
        if (self.secondary_coords is None) != (base_secondary is None):
            raise ValueError("The fitted residual model and verification fields must use the same grids.")
        if base_secondary is None:
            return (base_target,), (self.verification_coords,)
        return (base_target, base_secondary), (self.verification_coords, self.secondary_coords)

    def _decode_targets(self, codes, coordinates):
        # Decode the concatenated verification subspaces after joint conditioning.
        if len(coordinates) == 1:
            return (coordinates[0].decode(codes),)
        split = coordinates[0].modes.shape[0]
        return coordinates[0].decode(codes[..., :split]), coordinates[1].decode(codes[..., split:])

    def update(self, base_fine, base_target, fine=None, *, base_secondary=None):
        targets, coords = self._target_fields(base_target, base_secondary)
        if fine is None:
            predicted = tuple(base + model.centre for base, model in zip(targets, coords, strict=True))
            return (base_fine + self.fine_coords.centre, *predicted)
        fine = _tensor(fine)
        if fine.shape != base_fine.shape or not torch.isfinite(fine).all():
            raise ValueError("Supply measured F on the same basis loads and physical probes")
        known = self.fine_coords.encode(fine - base_fine)
        offsets = self._decode_targets(known @ self.gain, coords)
        return (fine, *(base + offset for base, offset in zip(targets, offsets, strict=True)))

    def sample(self, base_fine, base_target, *, base_secondary=None, fine=None, draws=32, seed=0):
        """Sample linked F/R residuals, with independent innovations across candidates."""
        if not isinstance(draws, (int, np.integer)) or draws < 1:
            raise ValueError("Use a positive integer number of residual draws")
        rng = np.random.default_rng(seed)
        shape = (draws, len(base_fine))
        r = _tensor(rng.standard_normal((*shape, self.gain.shape[1]))) @ self.innovation_factor.T
        targets, coords = self._target_fields(base_target, base_secondary)
        if fine is None:
            f = _tensor(rng.standard_normal((*shape, self.gain.shape[0]))) @ self.fine_factor.T
            offsets = self._decode_targets(f @ self.gain + r, coords)
            return (base_fine + self.fine_coords.decode(f),
                    *(base + offset for base, offset in zip(targets, offsets, strict=True)))
        measured, *mean_r = self.update(base_fine, base_target, fine, base_secondary=base_secondary)
        innovations = self._decode_targets(r, coords)
        return (measured.expand(draws, *measured.shape),
                *(mean + innovation - model.centre
                  for mean, innovation, model in zip(mean_r, innovations, coords, strict=True)))


@dataclass(frozen=True)
class SignedConditioning:
    """A signed transfer ensemble and calibration from geometrically held-out predictions."""

    base: SignedLoadTransfer
    models: object
    method: str
    error: SignedErrorModel
    calibration_folds: tuple

    @classmethod
    def fit(cls, x, coarse, fine, verification, *, secondary=None, method="neural", folds=5, buffer_mm=9.0, rank=6,
            shrinkage=0.35, ridge=0.15, epochs=180, seeds=FIT_SEEDS, fold_seed=9514):
        x, coarse, fine, verification = _archive(x, coarse, fine, verification)
        secondary = _second_grid(secondary, verification)
        seeds = tuple(seeds)
        if method not in ("neural", "neural_rank", "kernel"):
            raise ValueError("Unknown signed-transfer base model")
        if method != "kernel" and (not seeds or not isinstance(epochs, (int, np.integer)) or epochs < 1):
            raise ValueError("Use a nonempty ensemble and positive epoch count")
        plans = _folds(x, folds, buffer_mm, fold_seed)
        fine_error = np.empty_like(fine, dtype=float)
        target_error = np.empty_like(verification, dtype=float)
        secondary_error = None if secondary is None else np.empty_like(secondary, dtype=float)
        for train, test in plans:
            base, models = _fit_base(
                x[train], coarse[train], fine[train], verification[train], method, epochs, seeds,
                secondary=None if secondary is None else secondary[train],
            )
            predicted = _base_fields(base, models, method, x[test], coarse[test]).detach().numpy()
            fine_error[test] = fine[test] - predicted[:, 0]
            target_error[test] = verification[test] - predicted[:, 1]
            if secondary_error is not None:
                secondary_error[test] = secondary[test] - predicted[:, 2]
        error = SignedErrorModel.fit(fine_error, target_error, secondary=secondary_error, rank=rank,
                                     shrinkage=shrinkage, ridge=ridge)
        base, models = _fit_base(x, coarse, fine, verification, method, epochs, seeds, secondary=secondary)
        return cls(base, models, method, error, plans)

    def predict_base(self, x, coarse):
        """Return the base signed means as (F, R9) or (F, R9, R8)."""
        fields = _base_fields(self.base, self.models, self.method, x, coarse)
        return fields.unbind(dim=1)

    def predict(self, x, coarse, *, fine=None):
        """Return signed means, conditioned on optional measured F at each geometry."""
        base_fine, target, *extra = self.predict_base(x, coarse)
        return self.error.update(base_fine, target, fine=fine, base_secondary=extra[0] if extra else None)

    def sample(self, x, coarse, *, fine=None, draws=32, seed=0):
        """Return one joint sample array per level, with draw and candidate axes."""
        base_fine, target, *extra = self.predict_base(x, coarse)
        return self.error.sample(base_fine, target, fine=fine, draws=draws, seed=seed,
                                 base_secondary=extra[0] if extra else None)


def archive_cross_validation(x, coarse, fine, verification, *, secondary=None, outer_folds=5,
                             buffer_mm=9.0, fold_seed=9514, **fit_options):
    """Test unseen geometries, adding an R9/R8 axis after geometry for both grids."""
    x, coarse, fine, verification = _archive(x, coarse, fine, verification)
    secondary = _second_grid(secondary, verification)
    plans = _folds(x, outer_folds, buffer_mm, fold_seed + 1)
    shape = verification.shape if secondary is None else (len(x), 2, *verification.shape[1:])
    predictions = {label: np.empty(shape, dtype=float) for label in ("base", "unobserved", "observed")}
    for train, test in plans:
        model = SignedConditioning.fit(
            x[train], coarse[train], fine[train], verification[train], buffer_mm=buffer_mm, fold_seed=fold_seed,
            secondary=None if secondary is None else secondary[train], **fit_options,
        )
        base_fine, target, *extra = model.predict_base(x[test], coarse[test])
        fields = (base_fine, target)
        options = {"base_secondary": extra[0] if extra else None}
        values = {
            "base": (*fields, *extra),
            "unobserved": model.error.update(*fields, **options),
            "observed": model.error.update(*fields, fine=fine[test], **options),
        }
        for key, fields in values.items():
            result = fields[1] if secondary is None else torch.stack(fields[1:], dim=1)
            predictions[key][test] = result.detach().numpy()
    return predictions, plans
