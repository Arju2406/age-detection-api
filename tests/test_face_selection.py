"""Face-selection policy tests (confidence, size, clamping, multiple faces)."""

from __future__ import annotations

import numpy as np
import pytest

from app.detection import _Face, _select_face
from app.errors import AgeCheckError
from tests.conftest import make_settings


def detection_row(x: float, y: float, width: float, height: float, score: float) -> list[float]:
    """Build a YuNet-style 15-column row; only box and score are inspected."""

    row = [0.0] * 15
    row[0:4] = [x, y, width, height]
    row[14] = score
    return row


def rows(*items: list[float]) -> np.ndarray:
    return np.array(items, dtype=np.float32)


def test_no_detections_means_no_face() -> None:
    for raw in (None, np.empty((0, 15), dtype=np.float32)):
        with pytest.raises(AgeCheckError) as raised:
            _select_face(raw, 600, 600, make_settings())
        assert raised.value.code == "no_face"
        assert raised.value.message == "No face detected in the image."


def test_detections_below_score_threshold_are_ignored() -> None:
    raw = rows(detection_row(100, 100, 150, 150, 0.69))

    with pytest.raises(AgeCheckError) as raised:
        _select_face(raw, 600, 600, make_settings(face_score_threshold=0.7))

    assert raised.value.code == "no_face"


def test_score_equal_to_threshold_is_accepted() -> None:
    # 0.5 is exactly representable in float32, unlike 0.7.
    raw = rows(detection_row(100, 100, 150, 150, 0.5))

    face = _select_face(raw, 600, 600, make_settings(face_score_threshold=0.5))

    assert face == _Face(left=100, top=100, right=250, bottom=250, score=0.5)


def test_face_smaller_than_minimum_is_rejected() -> None:
    raw = rows(detection_row(100, 100, 47, 80, 0.95))

    with pytest.raises(AgeCheckError) as raised:
        _select_face(raw, 600, 600, make_settings(min_face_size=48))

    assert raised.value.code == "face_too_small"
    assert raised.value.message == (
        "The detected face is too small. The face must be at least 48 pixels wide and tall."
    )


def test_face_must_meet_minimum_in_both_dimensions() -> None:
    raw = rows(detection_row(100, 100, 120, 47, 0.95))

    with pytest.raises(AgeCheckError) as raised:
        _select_face(raw, 600, 600, make_settings(min_face_size=48))

    assert raised.value.code == "face_too_small"


def test_multiple_usable_faces_are_rejected_by_default() -> None:
    raw = rows(
        detection_row(50, 50, 100, 100, 0.99),
        detection_row(300, 200, 80, 80, 0.80),
    )

    with pytest.raises(AgeCheckError) as raised:
        _select_face(raw, 600, 600, make_settings(allow_multiple_faces=False))

    assert raised.value.code == "multiple_faces"
    assert raised.value.message == (
        "Multiple faces detected. Send an image containing only one person."
    )


def test_multiple_faces_allowed_selects_largest_even_if_less_confident() -> None:
    raw = rows(
        detection_row(50, 50, 100, 100, 0.99),
        detection_row(300, 100, 200, 180, 0.75),
    )

    face = _select_face(raw, 700, 600, make_settings(allow_multiple_faces=True))

    assert (face.left, face.top, face.right, face.bottom) == (300, 100, 500, 280)


def test_area_tie_is_broken_by_higher_score() -> None:
    raw = rows(
        detection_row(10, 10, 100, 100, 0.80),
        detection_row(200, 10, 100, 100, 0.90),
    )

    face = _select_face(raw, 500, 400, make_settings(allow_multiple_faces=True))

    assert face.left == 200


def test_tiny_extra_detection_does_not_trigger_multiple_faces() -> None:
    raw = rows(
        detection_row(50, 50, 200, 200, 0.95),
        detection_row(500, 50, 20, 20, 0.99),  # too small to be usable
    )

    face = _select_face(raw, 700, 600, make_settings(allow_multiple_faces=False))

    assert (face.left, face.top, face.right, face.bottom) == (50, 50, 250, 250)


def test_boxes_are_clipped_to_image_bounds() -> None:
    raw = rows(detection_row(-20, -10, 120, 120, 0.9))

    face = _select_face(raw, 200, 200, make_settings())

    assert (face.left, face.top, face.right, face.bottom) == (0, 0, 100, 110)
    assert (face.width, face.height) == (100, 110)


def test_face_outside_image_is_ignored() -> None:
    raw = rows(detection_row(300, 300, 100, 100, 0.95))

    with pytest.raises(AgeCheckError) as raised:
        _select_face(raw, 200, 200, make_settings())

    assert raised.value.code == "no_face"


@pytest.mark.parametrize(
    "row",
    [
        [100, 100, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # too few columns
        [float("nan"), 100, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.99],
        [100, 100, 0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.99],
        [100, 100, 100, -50, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.99],
        [100, 100, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, float("nan")],
    ],
)
def test_malformed_rows_are_ignored(row: list[float]) -> None:
    with pytest.raises(AgeCheckError) as raised:
        _select_face(np.array([row], dtype=np.float32), 600, 600, make_settings())

    assert raised.value.code == "no_face"
