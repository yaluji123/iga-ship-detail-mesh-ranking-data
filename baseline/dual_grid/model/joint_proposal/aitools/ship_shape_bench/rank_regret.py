"""Score a single fine-grid promotion using common posterior scenarios.

This is a finite-pool, one-step policy evaluation. A scenario contains the
joint fine observations and verification stresses of every candidate.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PromotionScore:
    candidate: int
    unobserved_regret_mpa: float
    observed_regret_mpa: float
    access_gain_mpa: float
    information_gain_mpa: float
    total_gain_mpa: float
    switch_fraction: float


@dataclass(frozen=True)
class PromotionScores:
    baseline_regret_mpa: float
    threshold_mpa: float
    draw_count: int
    folds: int
    queries: tuple[PromotionScore, ...]

    @property
    def best_candidate(self) -> int | None:
        """Choose the largest estimated regret reduction if spending a solve."""
        best = max(self.queries, key=lambda s: s.total_gain_mpa, default=None)
        return best.candidate if best is not None else None


def _mask(value, count, label):
    mask = np.asarray(value)
    if mask.shape != (count,) or mask.dtype.kind != "b":
        raise ValueError(f"{label} must be a Boolean mask of the candidate axis")
    return mask


def _held_out_folds(count, folds, seed, draw_groups):
    rng = np.random.default_rng(seed)
    if draw_groups is None:
        return np.array_split(rng.permutation(count), folds)
    groups = np.asarray(draw_groups)
    if groups.shape != (count,):
        raise ValueError("draw_groups must have one label per draw")
    _, group_id = np.unique(groups, return_inverse=True)
    group_count = int(group_id.max()) + 1
    if folds > group_count:
        raise ValueError("Number of folds exceeds number of draw groups")
    plans = np.array_split(rng.permutation(group_count), folds)
    return [np.flatnonzero(np.isin(group_id, group)) for group in plans]


def _conditional_losses(fine_train, fine_test, loss_train, max_components, ridge):
    """Fit the observation normalization, principal axes and ridge on training draws."""
    average = loss_train.mean(axis=0)
    predicted = np.broadcast_to(average, (len(fine_test), len(average)))
    if max_components == 0 or len(average) == 1:
        return predicted

    centre = fine_train.mean(axis=0)
    scale = np.maximum(fine_train.std(axis=0), 1e-8)
    standardized = (fine_train - centre) / scale
    if not np.any(standardized):
        return predicted
    left, singular, axes = np.linalg.svd(standardized, full_matrices=False)
    keep = min(max_components, np.count_nonzero(singular > singular[0] * 1e-10))
    singular = singular[:keep]
    coefficient = left[:, :keep].T @ (loss_train - average)
    shrinkage = singular / (singular**2 + len(fine_train) * ridge)
    projected = ((fine_test - centre) / scale) @ axes[:keep].T
    return predicted + projected @ (shrinkage[:, None] * coefficient)


def score_promotions(
    fine_draws,
    target_draws,
    returnable,
    *,
    eligible=None,
    query_indices=None,
    threshold_mpa=0.0,
    folds=4,
    max_components=4,
    ridge=0.1,
    seed=0,
    draw_groups=None,
):
    """Estimate the benefit of releasing one candidate and observing its fine field.

    Draw axes are [scenario, candidate, component]. For scalar fine observations
    or verification peaks, omit the last axis. Verification components are
    nonaggregated outputs whose maximum is the stress objective. Preserve the
    scenario correspondence across candidates, across fine components and between
    the fine and verification draws. For signed fields, supply nonnegative
    verification stress peaks after the physical load and stress reductions.

    The common oracle sees the verification stresses and chooses the best member
    of the full physically eligible pool. The loss of returning candidate i is
    max(peak_i - oracle_peak - threshold_mpa, 0). Use threshold_mpa=0 for
    expected stress regret and threshold_mpa=1 for a 1 MPa indifference band.

    The baseline can choose among returnable candidates, which should include
    the verified fallback. Evaluating candidate j makes it also returnable.
    Access gain assumes access to j while ignoring its observation. Information
    gain compares that policy with selection conditional on j's fine observation.
    If additional return constraints apply, encode a fixed mask beforehand.
    An explicit query may refer to an already returnable member to assess
    information alone. The default queries eligible, nonreturnable members.

    Each fold learns unconditional loss and a linear approximation to
    conditional loss from other scenarios, then scores the chosen action on
    the held-out scenarios. Optional draw_groups keep related scenarios in the
    same fold. The approximation uses ridge on a truncated, standardized PCA
    representation of the observed F response. It is a policy-value estimate
    under the supplied posterior, with no guarantee about true solver outcomes.
    Finite-sample or model error can produce negative effects, which are retained.
    """
    fine = np.asarray(fine_draws, dtype=float)
    target = np.asarray(target_draws, dtype=float)
    if fine.ndim == 2:
        fine = fine[..., None]
    if target.ndim == 3 and target.shape[2] > 0:
        target = target.max(axis=-1)
    if fine.ndim != 3 or target.ndim != 2 or fine.shape[:2] != target.shape or not fine.shape[2]:
        raise ValueError("Fine and target draws must share scenario and candidate axes")
    count, size = target.shape
    if not isinstance(folds, (int, np.integer)) or not 2 <= folds <= count or count < 4:
        raise ValueError("At least four draws and two folds are required")
    if not isinstance(max_components, (int, np.integer)) or max_components < 0:
        raise ValueError("max_components must be a nonnegative integer")
    if not np.isfinite([threshold_mpa, ridge]).all() or min(threshold_mpa, ridge) < 0:
        raise ValueError("threshold_mpa and ridge must be finite and nonnegative")

    baseline = _mask(returnable, size, "returnable")
    feasible = np.ones(size, dtype=bool) if eligible is None else _mask(eligible, size, "eligible")
    current = np.flatnonzero(baseline)
    if not len(current) or np.any(baseline & ~feasible):
        raise ValueError("Returnable candidates must be nonempty and physically eligible")
    if query_indices is None:
        queries = np.flatnonzero(feasible & ~baseline)
    else:
        queries = np.asarray(tuple(query_indices))
        if queries.size and (queries.ndim != 1 or queries.dtype.kind not in "iu"):
            raise ValueError("query_indices must be integer candidate indices")
        queries = queries.astype(int)
    if (np.any(queries < 0) or np.any(queries >= size) or not np.all(feasible[queries])
            or len(np.unique(queries)) != len(queries)):
        raise ValueError("Query candidates must be unique and physically eligible")
    if not np.isfinite(fine[:, queries]).all() or not np.isfinite(target[:, feasible]).all():
        raise ValueError("Query observations and eligible target draws must be finite")

    oracle = target[:, feasible].min(axis=1)
    losses = np.zeros_like(target)
    losses[:, feasible] = np.maximum(target[:, feasible] - oracle[:, None] - threshold_mpa, 0.0)
    actions = [np.union1d(current, [candidate]) for candidate in queries]
    baseline_loss = 0.0
    query_totals = np.zeros((len(queries), 3))
    for test in _held_out_folds(count, folds, seed, draw_groups):
        training = np.ones(count, dtype=bool)
        training[test] = False
        train_loss = losses[training]
        mean_loss = train_loss.mean(axis=0)
        fallback = current[mean_loss[current].argmin()]
        baseline_loss += losses[test, fallback].sum()
        for i, (candidate, choices) in enumerate(zip(queries, actions, strict=True)):
            best_without_observation = choices[mean_loss[choices].argmin()]
            conditional = _conditional_losses(
                fine[training, candidate], fine[test, candidate], train_loss[:, choices], max_components, ridge
            )
            selected = choices[conditional.argmin(axis=1)]
            query_totals[i] += (losses[test, best_without_observation].sum(),
                                losses[test, selected].sum(),
                                np.count_nonzero(selected != best_without_observation))

    base = float(baseline_loss / count)
    scores = []
    for candidate, (unobserved, observed, switches) in zip(queries, query_totals / count, strict=True):
        scores.append(PromotionScore(
            candidate=int(candidate),
            unobserved_regret_mpa=float(unobserved),
            observed_regret_mpa=float(observed),
            access_gain_mpa=base - float(unobserved),
            information_gain_mpa=float(unobserved - observed),
            total_gain_mpa=base - float(observed),
            switch_fraction=float(switches),
        ))
    return PromotionScores(base, float(threshold_mpa), count, folds, tuple(scores))


def _self_test():
    """Check exact small binary scenarios with balanced held-out draw groups."""
    n = 16
    groups = np.repeat(np.arange(n // 2), 2)
    signal = np.tile([-1.0, 1.0], n // 2)
    fine = np.column_stack((np.zeros(n), signal))
    peaks = np.column_stack((5.0 + np.zeros(n), 5.0 + 5.0 * signal))
    score = score_promotions(fine, peaks, [True, False], draw_groups=groups)
    np.testing.assert_allclose([score.baseline_regret_mpa, score.queries[0].access_gain_mpa,
                                score.queries[0].information_gain_mpa, score.queries[0].switch_fraction],
                               [2.5, 0, 2.5, 0.5])

    # Measuring the worse candidate can inform the choice among other returnable candidates.
    mutual_fine = np.column_stack((np.zeros(n), np.zeros(n), signal))
    mutual_peaks = np.column_stack((5.0 + 4.0 * signal, 5.0 - 4.0 * signal, np.full(n, 20.0)))
    score = score_promotions(mutual_fine, mutual_peaks, [True, True, False], draw_groups=groups)
    np.testing.assert_allclose([score.baseline_regret_mpa, score.queries[0].access_gain_mpa,
                                score.queries[0].information_gain_mpa, score.queries[0].observed_regret_mpa],
                               [4.0, 0, 4.0, 0])
    independent = mutual_fine.copy()
    independent[:, 2] = np.tile([-1.0, -1.0, 1.0, 1.0], n // 4)
    score = score_promotions(independent, mutual_peaks, [True, True, False],
                             folds=2, draw_groups=np.repeat(np.arange(n // 4), 4))
    np.testing.assert_allclose(score.queries[0].information_gain_mpa, 0.0)

    useful_unobserved = np.tile([10.0, 8.0], (n, 1))
    score = score_promotions(np.zeros_like(fine), useful_unobserved, [True, False], threshold_mpa=1.0)
    np.testing.assert_allclose([score.baseline_regret_mpa, score.queries[0].access_gain_mpa,
                                score.queries[0].information_gain_mpa], [1.0, 1.0, 0.0])

    # The governing region changes by scenario. Its maximum must be taken before averaging.
    regional = np.full((n, 2, 2), 5.0)
    regional[:, 1, 0] = np.where(signal < 0, 8.0, 0.0)
    regional[:, 1, 1] = np.where(signal > 0, 8.0, 0.0)
    score = score_promotions(fine, regional, [True, False], draw_groups=groups)
    np.testing.assert_allclose(score.queries[0].total_gain_mpa, 0.0)
    assert score.best_candidate == 1
    print("Rank regret self-checks passed")


if __name__ == "__main__":
    _self_test()
