"""Pure-numpy verification metrics: accuracy, ROC/AUC, TAR@FAR, 10-fold."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Scores may be NaN when embedding failed for either image in the pair.
INVALID = np.nan


@dataclass(frozen=True)
class FoldAccuracyResult:
    fold: int
    threshold: float
    accuracy: float
    n_pairs: int
    n_failed_excluded: int


@dataclass(frozen=True)
class CrossValResult:
    fold_results: list[FoldAccuracyResult]
    mean_accuracy: float
    std_accuracy: float
    thresholds: list[float]


@dataclass(frozen=True)
class RocResult:
    auc: float
    tar_at_far: dict[float, float]
    n_positive: int
    n_negative: int
    n_failed_excluded: int


def pair_scores_from_embeddings(
    emb_a: np.ndarray | None,
    emb_b: np.ndarray | None,
    *,
    higher_is_better: bool,
) -> float:
    """Cosine similarity or L2 distance; NaN if either embedding is missing."""
    if emb_a is None or emb_b is None:
        return float(INVALID)
    a = np.asarray(emb_a, dtype=np.float64).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Embedding shape mismatch: {a.shape} vs {b.shape}")
    if higher_is_better:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        return float(np.dot(a, b) / denom)
    return float(np.linalg.norm(a - b))


def is_valid_score(score: float) -> bool:
    return bool(np.isfinite(score))


def predict_match(score: float, threshold: float, *, higher_is_better: bool) -> bool:
    if higher_is_better:
        return bool(score >= threshold)
    return bool(score <= threshold)


def accuracy_at_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    *,
    higher_is_better: bool,
    failed_as_wrong: bool,
) -> tuple[float, int]:
    """Return (accuracy, n_evaluated).

    ``labels`` are boolean match labels. Invalid (NaN) scores are either counted
    as wrong decisions (``failed_as_wrong=True``) or excluded.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")

    valid = np.isfinite(scores)
    if failed_as_wrong:
        preds = np.zeros(scores.shape, dtype=bool)
        preds[valid] = np.array(
            [
                predict_match(float(s), threshold, higher_is_better=higher_is_better)
                for s in scores[valid]
            ],
            dtype=bool,
        )
        # Counting as a wrong decision means they never contribute a correct mark.
        correct = np.zeros(scores.shape, dtype=bool)
        correct[valid] = preds[valid] == labels[valid]
        n = int(scores.size)
        if n == 0:
            return 0.0, 0
        return float(correct.sum() / n), n

    if not np.any(valid):
        return 0.0, 0
    s = scores[valid]
    y = labels[valid]
    if higher_is_better:
        preds = s >= threshold
    else:
        preds = s <= threshold
    n = int(s.size)
    return float(np.mean(preds == y)), n


def best_threshold_for_accuracy(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    higher_is_better: bool,
    failed_as_wrong: bool,
) -> float:
    """Pick the threshold that maximises accuracy on the given pairs."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    valid = np.isfinite(scores)
    if not np.any(valid):
        return 0.0

    vals = np.unique(scores[valid])
    # Candidate thresholds: each unique score, plus a point beyond the range so
    # "accept nothing" / "accept everything" extremes are covered.
    if higher_is_better:
        lo = float(vals.min()) - 1e-6
        hi = float(vals.max()) + 1e-6
        candidates = np.concatenate([[lo], vals, [hi]])
    else:
        lo = float(vals.min()) - 1e-6
        hi = float(vals.max()) + 1e-6
        candidates = np.concatenate([[lo], vals, [hi]])

    best_thr = float(candidates[0])
    best_acc = -1.0
    for thr in candidates:
        acc, _ = accuracy_at_threshold(
            scores,
            labels,
            float(thr),
            higher_is_better=higher_is_better,
            failed_as_wrong=failed_as_wrong,
        )
        if acc > best_acc + 1e-15:
            best_acc = acc
            best_thr = float(thr)
        elif abs(acc - best_acc) <= 1e-15:
            # Tie-break: prefer stricter threshold (higher for cosine, lower for L2).
            if higher_is_better and thr > best_thr:
                best_thr = float(thr)
            elif (not higher_is_better) and thr < best_thr:
                best_thr = float(thr)
    return best_thr


def ten_fold_accuracy(
    scores: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    *,
    higher_is_better: bool,
    failed_as_wrong: bool,
) -> CrossValResult:
    """For each fold, tune threshold on the other folds; evaluate on the hold-out."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    folds = np.asarray(folds, dtype=int)
    if not (scores.shape == labels.shape == folds.shape):
        raise ValueError("scores, labels, and folds must match in shape")

    unique_folds = sorted(int(f) for f in np.unique(folds))
    fold_results: list[FoldAccuracyResult] = []
    for fold in unique_folds:
        train = folds != fold
        test = folds == fold
        thr = best_threshold_for_accuracy(
            scores[train],
            labels[train],
            higher_is_better=higher_is_better,
            failed_as_wrong=failed_as_wrong,
        )
        acc, n_eval = accuracy_at_threshold(
            scores[test],
            labels[test],
            thr,
            higher_is_better=higher_is_better,
            failed_as_wrong=failed_as_wrong,
        )
        n_failed = int(np.sum(~np.isfinite(scores[test])))
        fold_results.append(
            FoldAccuracyResult(
                fold=fold,
                threshold=thr,
                accuracy=acc,
                n_pairs=n_eval,
                n_failed_excluded=0 if failed_as_wrong else n_failed,
            )
        )

    accs = np.array([fr.accuracy for fr in fold_results], dtype=np.float64)
    return CrossValResult(
        fold_results=fold_results,
        mean_accuracy=float(accs.mean()) if accs.size else 0.0,
        std_accuracy=float(accs.std(ddof=0)) if accs.size else 0.0,
        thresholds=[fr.threshold for fr in fold_results],
    )


def roc_and_tar(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    higher_is_better: bool,
    far_targets: tuple[float, ...] = (1e-2, 1e-3),
) -> RocResult:
    """ROC AUC and TAR at given FAR targets on valid pairs only.

    Failed (NaN) pairs are excluded from ROC; their count is reported.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    valid = np.isfinite(scores)
    n_failed = int(np.sum(~valid))
    s = scores[valid]
    y = labels[valid]
    if s.size == 0:
        return RocResult(
            auc=float("nan"),
            tar_at_far={t: float("nan") for t in far_targets},
            n_positive=0,
            n_negative=0,
            n_failed_excluded=n_failed,
        )

    # Work in "higher is better" similarity space for ROC.
    sim = s if higher_is_better else -s
    pos = sim[y]
    neg = sim[~y]
    n_pos = int(pos.size)
    n_neg = int(neg.size)
    auc = _auc_mann_whitney(pos, neg)

    tar_at_far: dict[float, float] = {}
    for far in far_targets:
        thr_sim = threshold_for_far(neg, far)
        if n_pos == 0:
            tar_at_far[far] = float("nan")
        else:
            tar_at_far[far] = float(np.mean(pos >= thr_sim))

    return RocResult(
        auc=auc,
        tar_at_far=tar_at_far,
        n_positive=n_pos,
        n_negative=n_neg,
        n_failed_excluded=n_failed,
    )


def threshold_for_far(negative_scores: np.ndarray, far_target: float) -> float:
    """Lowest similarity threshold with FAR ≤ ``far_target`` (score ≥ thr ⇒ accept).

    ``negative_scores`` must already be in higher-is-better space.
    With N negatives, FAR resolution is 1/N.
    """
    neg = np.asarray(negative_scores, dtype=np.float64)
    if neg.size == 0:
        return float("inf")
    if far_target < 0:
        raise ValueError("far_target must be ≥ 0")
    max_fa = int(np.floor(far_target * neg.size + 1e-12))
    order = np.sort(neg)[::-1]  # descending
    if max_fa <= 0:
        # No false accepts allowed: threshold just above the highest negative.
        return float(np.nextafter(order[0], np.inf))
    if max_fa >= neg.size:
        return float(np.nextafter(order[-1], -np.inf))
    # Allow at most max_fa accepts: start just above order[max_fa] (0-based,
    # descending), then walk upward past any ties until count(neg >= thr) <= max_fa.
    boundary = order[max_fa]
    thr = float(np.nextafter(boundary, np.inf))
    while int(np.sum(neg >= thr)) > max_fa:
        # Move just above the next surviving negative.
        surviving = neg[neg >= thr]
        if surviving.size == 0:
            break
        thr = float(np.nextafter(float(surviving.min()), np.inf))
    return thr


def far_upper_bound(false_accepts: int, n_negative: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper confidence bound on FAR.

    Largest p with P(X ≤ false_accepts | n_negative, p) ≥ 1 − confidence.
    For 0 false accepts this is 1 − (1 − confidence)^(1/n) ≈ 3/n at 95%.
    """
    if n_negative <= 0:
        return float("nan")
    if not 0 <= false_accepts <= n_negative:
        raise ValueError("false_accepts must be in [0, n_negative]")
    if false_accepts == n_negative:
        return 1.0
    alpha = 1.0 - confidence

    def binom_cdf(p: float) -> float:
        log_p = math.log(p)
        log_q = math.log1p(-p)
        total = 0.0
        for i in range(false_accepts + 1):
            total += math.exp(
                math.lgamma(n_negative + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n_negative - i + 1)
                + i * log_p
                + (n_negative - i) * log_q
            )
        return total

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if binom_cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def calibrated_cosine_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    far_target: float = 1e-3,
) -> tuple[float, float, int]:
    """Return (threshold, TAR, n_negatives) for cosine scores (higher better).

    Threshold is the lowest value with FAR ≤ ``far_target`` on mismatch pairs.
    Failed pairs are excluded.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    valid = np.isfinite(scores)
    s = scores[valid]
    y = labels[valid]
    neg = s[~y]
    pos = s[y]
    thr = threshold_for_far(neg, far_target)
    tar = float(np.mean(pos >= thr)) if pos.size else float("nan")
    return thr, tar, int(neg.size)


def best_accuracy_threshold_all(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    higher_is_better: bool,
) -> tuple[float, float]:
    """Threshold maximising accuracy on all valid pairs; returns (thr, acc)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    thr = best_threshold_for_accuracy(
        scores,
        labels,
        higher_is_better=higher_is_better,
        failed_as_wrong=False,
    )
    acc, _ = accuracy_at_threshold(
        scores,
        labels,
        thr,
        higher_is_better=higher_is_better,
        failed_as_wrong=False,
    )
    return thr, acc


def _auc_mann_whitney(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC via Mann–Whitney U (probability a random positive ranks above a negative)."""
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # For each positive, count negatives strictly below it plus half of the ties.
    neg_sorted = np.sort(neg)
    total = 0.0
    for p in pos:
        below = int(np.searchsorted(neg_sorted, p, side="left"))
        above = int(np.searchsorted(neg_sorted, p, side="right"))
        ties = above - below
        total += below + 0.5 * ties
    return float(total / (pos.size * neg.size))
