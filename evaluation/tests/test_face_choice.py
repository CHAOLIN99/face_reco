"""Centre-closest face selection (no real images)."""

from __future__ import annotations

from evaluation.pipelines import BoundingBox, DetectedFace, choose_centre_closest_face


def _face(x: float, y: float, w: float, h: float) -> DetectedFace:
    return DetectedFace(box=BoundingBox(x=x, y=y, width=w, height=h), landmarks=None)


def test_chooses_centre_closest_among_several() -> None:
    # Image 100×100; centre at (50, 50).
    left = _face(0, 40, 20, 20)  # centre (10, 50)
    centre = _face(40, 40, 20, 20)  # centre (50, 50)
    right = _face(80, 40, 20, 20)  # centre (90, 50)
    # Intentionally put the centred face last so "first detection" would be wrong.
    chosen = choose_centre_closest_face([left, right, centre], 100, 100)
    assert chosen is centre


def test_empty_returns_none() -> None:
    assert choose_centre_closest_face([], 100, 100) is None


def test_single_centred_face_returned() -> None:
    only = _face(30, 30, 40, 40)
    assert choose_centre_closest_face([only], 100, 100) is only


def test_bystander_not_covering_centre_is_rejected() -> None:
    # Closest box does not contain the image centre: the centred face was missed.
    bystander = _face(10, 10, 5, 5)
    assert choose_centre_closest_face([bystander], 100, 100) is None


def test_closest_box_must_contain_centre_even_with_several() -> None:
    near = _face(55, 55, 10, 10)  # centre (60, 60), does not cover (50, 50)
    far = _face(0, 0, 10, 10)
    assert choose_centre_closest_face([far, near], 100, 100) is None
