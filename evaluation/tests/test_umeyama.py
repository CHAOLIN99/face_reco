"""Umeyama similarity tests matching web/src/recognition/align.ts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evaluation.pipelines import (
    ARCFACE_TEMPLATE,
    estimate_similarity_transform,
    transform_det,
)


def _rotate_scale_translate(
    p: np.ndarray, angle: float, scale: float, tx: float, ty: float
) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    x, y = float(p[0]), float(p[1])
    return np.array(
        [scale * (c * x - s * y) + tx, scale * (s * x + c * y) + ty],
        dtype=np.float64,
    )


def test_recovers_known_similarity_transform() -> None:
    angle = math.pi / 7
    scale = 1.35
    tx = 12.5
    ty = -8.25
    src = ARCFACE_TEMPLATE.copy()
    dst = np.stack(
        [_rotate_scale_translate(p, angle, scale, tx, ty) for p in src]
    )
    a, b, c, d, e, f = estimate_similarity_transform(src, dst)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    assert a == pytest.approx(scale * cos_a, abs=1e-10)
    assert b == pytest.approx(scale * sin_a, abs=1e-10)
    assert c == pytest.approx(scale * -sin_a, abs=1e-10)
    assert d == pytest.approx(scale * cos_a, abs=1e-10)
    assert e == pytest.approx(tx, abs=1e-10)
    assert f == pytest.approx(ty, abs=1e-10)


def test_shared_hand_computed_case_matches_ts_numbers() -> None:
    """Same hand-computed case as align.test.ts (π/7, 1.35, 12.5, −8.25)."""
    angle = math.pi / 7
    scale = 1.35
    tx = 12.5
    ty = -8.25
    # Expected linear parts from the closed form (TS assertions).
    expected_a = scale * math.cos(angle)
    expected_b = scale * math.sin(angle)
    expected_c = scale * -math.sin(angle)
    expected_d = scale * math.cos(angle)
    src = ARCFACE_TEMPLATE.copy()
    dst = np.stack(
        [_rotate_scale_translate(p, angle, scale, tx, ty) for p in src]
    )
    a, b, c, d, e, f = estimate_similarity_transform(src, dst)
    assert a == pytest.approx(expected_a, abs=1e-10)
    assert b == pytest.approx(expected_b, abs=1e-10)
    assert c == pytest.approx(expected_c, abs=1e-10)
    assert d == pytest.approx(expected_d, abs=1e-10)
    assert e == pytest.approx(tx, abs=1e-10)
    assert f == pytest.approx(ty, abs=1e-10)
    # Apply to first template point.
    p = src[0]
    got_x = a * p[0] + c * p[1] + e
    got_y = b * p[0] + d * p[1] + f
    assert got_x == pytest.approx(dst[0, 0], abs=1e-9)
    assert got_y == pytest.approx(dst[0, 1], abs=1e-9)


def test_never_reflection_for_mirrored_landmarks() -> None:
    mirrored = ARCFACE_TEMPLATE.copy()
    mirrored[:, 0] = 112.0 - mirrored[:, 0]
    a, b, c, d, _e, _f = estimate_similarity_transform(mirrored, ARCFACE_TEMPLATE)
    assert transform_det(a, b, c, d) > 0


def test_degenerate_landmarks_raise() -> None:
    src = np.ones((5, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="[Dd]egenerate"):
        estimate_similarity_transform(src, ARCFACE_TEMPLATE)
