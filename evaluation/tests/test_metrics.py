"""Hand-crafted metric tests — no faces or LFW data."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics import (
    accuracy_at_threshold,
    best_threshold_for_accuracy,
    calibrated_cosine_threshold,
    far_upper_bound,
    roc_and_tar,
    ten_fold_accuracy,
    threshold_for_far,
)


def test_accuracy_and_best_threshold_cosine() -> None:
    # Perfect separation at 0.5
    scores = np.array([0.9, 0.8, 0.1, 0.2], dtype=np.float64)
    labels = np.array([True, True, False, False])
    acc, n = accuracy_at_threshold(
        scores, labels, 0.5, higher_is_better=True, failed_as_wrong=False
    )
    assert n == 4
    assert acc == pytest.approx(1.0)
    thr = best_threshold_for_accuracy(
        scores, labels, higher_is_better=True, failed_as_wrong=False
    )
    acc2, _ = accuracy_at_threshold(
        scores, labels, thr, higher_is_better=True, failed_as_wrong=False
    )
    assert acc2 == pytest.approx(1.0)


def test_failure_accounting_both_ways() -> None:
    scores = np.array([0.9, np.nan, 0.1], dtype=np.float64)
    labels = np.array([True, True, False])
    acc_wrong, n_wrong = accuracy_at_threshold(
        scores, labels, 0.5, higher_is_better=True, failed_as_wrong=True
    )
    # pairs: match@0.9 correct, failed match wrong, mismatch@0.1 correct → 2/3
    assert n_wrong == 3
    assert acc_wrong == pytest.approx(2 / 3)

    acc_excl, n_excl = accuracy_at_threshold(
        scores, labels, 0.5, higher_is_better=True, failed_as_wrong=False
    )
    assert n_excl == 2
    assert acc_excl == pytest.approx(1.0)


def test_roc_auc_and_tar_at_far() -> None:
    # 4 positives high, 4 negatives low → AUC 1; TAR@any FAR = 1
    pos = np.array([0.95, 0.9, 0.85, 0.8])
    neg = np.array([0.2, 0.15, 0.1, 0.05])
    scores = np.concatenate([pos, neg])
    labels = np.array([True] * 4 + [False] * 4)
    roc = roc_and_tar(scores, labels, higher_is_better=True, far_targets=(0.25, 0.0))
    assert roc.auc == pytest.approx(1.0)
    assert roc.tar_at_far[0.25] == pytest.approx(1.0)
    assert roc.n_positive == 4
    assert roc.n_negative == 4


def test_auc_with_known_overlap() -> None:
    # One inverted pair: pos=[1,0], neg=[0.5] → AUC = 0.5
    scores = np.array([1.0, 0.0, 0.5])
    labels = np.array([True, True, False])
    roc = roc_and_tar(scores, labels, higher_is_better=True)
    assert roc.auc == pytest.approx(0.5)


def test_threshold_for_far_lowest_meeting_budget() -> None:
    # 1000 negatives; FAR≤1e-3 → max 1 false accept
    neg = np.linspace(0.0, 0.99, 1000)
    thr = threshold_for_far(neg, 1e-3)
    far = float(np.mean(neg >= thr))
    assert far <= 1e-3 + 1e-12
    # Lowest meeting the budget: relaxing slightly should exceed
    looser = float(np.nextafter(thr, -np.inf))
    assert float(np.mean(neg >= looser)) > 1e-3


def test_calibrated_cosine_threshold_reports_tar() -> None:
    rng = np.random.default_rng(0)
    pos = rng.normal(0.8, 0.05, size=100)
    neg = rng.normal(0.2, 0.05, size=1000)
    scores = np.concatenate([pos, neg])
    labels = np.array([True] * 100 + [False] * 1000)
    thr, tar, n_neg = calibrated_cosine_threshold(scores, labels, far_target=1e-3)
    assert n_neg == 1000
    assert float(np.mean(neg >= thr)) <= 1e-3 + 1e-12
    assert 0.0 <= tar <= 1.0


def test_ten_fold_no_leakage_crafted() -> None:
    """Threshold for fold 0 is tuned only on folds 1–9 (no hold-out leakage).

    Folds 1–9 separate cleanly at ~0.2 (matches≈0.3, mismatches≈0.1).
    Fold 0 separates at ~0.5 (matches≈0.6, mismatches≈0.4). A threshold
    learned from the other nine (~0.2) yields only 50% on fold 0, while the
    fold-0 oracle threshold yields 100% — so the hold-out was not used.
    """
    scores: list[float] = []
    labels: list[bool] = []
    folds: list[int] = []
    for fold in range(10):
        if fold == 0:
            scores.extend([0.6, 0.6, 0.4, 0.4])
        else:
            scores.extend([0.3, 0.3, 0.1, 0.1])
        labels.extend([True, True, False, False])
        folds.extend([fold, fold, fold, fold])

    scores_a = np.asarray(scores, dtype=np.float64)
    labels_a = np.asarray(labels, dtype=bool)
    folds_a = np.asarray(folds, dtype=int)

    thr_fold0 = best_threshold_for_accuracy(
        scores_a[folds_a == 0],
        labels_a[folds_a == 0],
        higher_is_better=True,
        failed_as_wrong=False,
    )
    acc_oracle, _ = accuracy_at_threshold(
        scores_a[folds_a == 0],
        labels_a[folds_a == 0],
        thr_fold0,
        higher_is_better=True,
        failed_as_wrong=False,
    )
    assert acc_oracle == pytest.approx(1.0)

    result = ten_fold_accuracy(
        scores_a,
        labels_a,
        folds_a,
        higher_is_better=True,
        failed_as_wrong=False,
    )
    fold0 = next(fr for fr in result.fold_results if fr.fold == 0)
    assert fold0.accuracy == pytest.approx(0.5)
    # Train folds separate at 0.1 vs 0.3; tie-break prefers the stricter (higher) thr.
    assert fold0.threshold == pytest.approx(0.3, abs=0.05)
    assert abs(fold0.threshold - thr_fold0) > 0.1


def test_far_upper_bound_zero_false_accepts_matches_closed_form() -> None:
    n = 3000
    assert far_upper_bound(0, n) == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-6)
    assert far_upper_bound(0, n) == pytest.approx(3 / n, rel=0.01)


def test_far_upper_bound_monotone_and_above_point_estimate() -> None:
    n = 2944
    bounds = [far_upper_bound(k, n) for k in range(5)]
    assert all(b2 > b1 for b1, b2 in zip(bounds, bounds[1:]))
    assert all(b > k / n for k, b in enumerate(bounds))
    # Exact one-sided 95% bound for k=2, n=2944 ≈ 6.3/n.
    assert bounds[2] * n == pytest.approx(6.296, abs=0.01)
