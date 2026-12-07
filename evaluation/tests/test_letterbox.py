"""Letterbox geometry matches web/src/detection/letterbox.ts (synthetic, no faces)."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.pipelines import compute_letterbox, letterbox_bgr, map_points_to_original


@pytest.mark.parametrize(
    ("w", "h", "cw", "ch"),
    [
        (250, 250, 640, 640),  # LFW: upscaled to fill
        (1280, 720, 640, 360),
        (300, 1000, 192, 640),
        (333, 1000, 213, 640),  # 213.12 → 213
        (1000, 1001, 639, 640),  # 639.36 → 639
    ],
)
def test_compute_letterbox_matches_browser(w: int, h: int, cw: int, ch: int) -> None:
    info = compute_letterbox(w, h)
    assert info.scale == pytest.approx(min(640 / w, 640 / h))
    assert (info.content_width, info.content_height) == (cw, ch)


def test_half_rounds_up_like_math_round() -> None:
    # 5 * (640 / 1280) = 2.5 → Math.round gives 3 (Python round would give 2).
    info = compute_letterbox(5, 1280)
    assert info.content_width == 3


@pytest.mark.parametrize(("w", "h"), [(250, 250), (1280, 720), (333, 1000), (97, 61)])
def test_point_round_trip(w: int, h: int) -> None:
    info = compute_letterbox(w, h)
    original = np.array([[0.0, 0.0], [w / 2, h / 2], [w * 0.13, h * 0.87], [w, h]])
    to_model = original * np.array(
        [info.content_width / w, info.content_height / h]
    )
    assert np.all(to_model[:, 0] <= 640) and np.all(to_model[:, 1] <= 640)
    np.testing.assert_allclose(map_points_to_original(to_model, info), original)


def test_letterbox_canvas_pads_bottom_right_with_black() -> None:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    canvas, info = letterbox_bgr(image)
    assert canvas.shape == (640, 640, 3)
    assert (info.content_width, info.content_height) == (640, 320)
    assert np.all(canvas[: info.content_height, : info.content_width] == 255)
    assert np.all(canvas[info.content_height :, :] == 0)
