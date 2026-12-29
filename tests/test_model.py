"""Real-model smoke tests using bundled models and a public-domain portrait."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.api import create_app
from app.detection import (
    _MODEL_SHA256,
    MODEL_DIR,
    MODEL_NAME,
    YUNET_MODEL_FILENAME,
    YunetDlibAgeDetector,
    _sha256_file,
)
from tests.conftest import PORTRAIT_PATH, TEST_TOKEN, make_image_bytes, make_settings, post_image

AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture(scope="module")
def real_detector() -> YunetDlibAgeDetector:
    return YunetDlibAgeDetector()


@pytest.fixture(scope="module")
def real_client(real_detector: YunetDlibAgeDetector) -> Iterator[TestClient]:
    app = create_app(settings=make_settings(), detector=real_detector)
    with TestClient(app) as test_client:
        yield test_client


def test_bundled_model_files_match_pinned_checksums() -> None:
    assert MODEL_NAME == "yunet-2026may+dlib-age-v1"
    for filename, expected in _MODEL_SHA256.items():
        path = MODEL_DIR / filename
        assert path.is_file(), f"missing model file: {path}"
        assert _sha256_file(path) == expected


def test_missing_or_tampered_model_file_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="missing"):
        YunetDlibAgeDetector(model_dir=tmp_path)

    tampered = tmp_path / YUNET_MODEL_FILENAME
    tampered.write_bytes(b"not the real model")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        YunetDlibAgeDetector(model_dir=tmp_path)


def test_real_portrait_returns_age_and_exact_success_shape(real_client: TestClient) -> None:
    response = post_image(
        real_client,
        PORTRAIT_PATH.read_bytes(),
        headers=AUTH,
        filename="portrait.jpg",
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "message", "data"}
    assert body["status"] == 1
    assert body["message"] == "Age detected successfully."
    assert set(body["data"]) == {"age"}
    assert isinstance(body["data"]["age"], int)
    # Public-domain official portrait of Barack Obama (2012, age 51).
    # Age estimation is approximate; this is a sanity range, not a precision claim.
    assert 35 <= body["data"]["age"] <= 55


def test_real_blank_image_returns_no_face(real_client: TestClient) -> None:
    blank = make_image_bytes(format="PNG", size=(480, 480), color=(255, 255, 255))

    response = post_image(real_client, blank, headers=AUTH, filename="blank.png")

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": "No face detected in the image.",
        "data": None,
    }


def test_real_non_portrait_scene_returns_no_face(real_client: TestClient) -> None:
    # A simple synthetic landscape/geometric scene; there is no face to find.
    scene = Image.new("RGB", (640, 480), (120, 180, 235))
    draw = ImageDraw.Draw(scene)
    draw.rectangle((0, 300, 640, 480), fill=(40, 140, 60))
    draw.ellipse((450, 40, 560, 150), fill=(255, 220, 80))
    out = io.BytesIO()
    scene.save(out, format="JPEG")

    response = post_image(real_client, out.getvalue(), headers=AUTH, filename="scene.jpg")

    assert response.status_code == 200
    assert response.json()["status"] == 0
    assert response.json()["message"] == "No face detected in the image."


def _two_person_image() -> bytes:
    portrait = Image.open(PORTRAIT_PATH).convert("RGB")
    canvas = Image.new("RGB", (portrait.width * 2, portrait.height), (255, 255, 255))
    canvas.paste(portrait, (0, 0))
    canvas.paste(portrait, (portrait.width, 0))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_real_two_faces_are_rejected_by_default(real_client: TestClient) -> None:
    response = post_image(real_client, _two_person_image(), headers=AUTH, filename="two.jpg")

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": "Multiple faces detected. Send an image containing only one person.",
        "data": None,
    }


def test_real_two_faces_allowed_uses_largest_face(
    real_detector: YunetDlibAgeDetector,
) -> None:
    settings = make_settings(allow_multiple_faces=True)
    app = create_app(settings=settings, detector=real_detector)

    with TestClient(app) as test_client:
        response = post_image(test_client, _two_person_image(), headers=AUTH, filename="two.jpg")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == 1
    assert body["message"] == "Age detected successfully."
    assert 35 <= body["data"]["age"] <= 55


def test_real_small_face_is_rejected_when_below_min_face_size(
    real_detector: YunetDlibAgeDetector,
) -> None:
    settings = make_settings(min_face_size=300)
    app = create_app(settings=settings, detector=real_detector)

    with TestClient(app) as test_client:
        response = post_image(
            test_client, PORTRAIT_PATH.read_bytes(), headers=AUTH, filename="portrait.jpg"
        )

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": (
            "The detected face is too small. The face must be at least 300 pixels wide and tall."
        ),
        "data": None,
    }


def test_real_face_below_score_threshold_is_rejected(
    real_detector: YunetDlibAgeDetector,
) -> None:
    settings = make_settings(face_score_threshold=0.99)
    app = create_app(settings=settings, detector=real_detector)

    with TestClient(app) as test_client:
        response = post_image(
            test_client, PORTRAIT_PATH.read_bytes(), headers=AUTH, filename="portrait.jpg"
        )

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": "No face detected in the image.",
        "data": None,
    }


def test_real_pipeline_handles_transparent_png(real_client: TestClient) -> None:
    portrait = Image.open(PORTRAIT_PATH).convert("RGBA")
    # A fully transparent border should be flattened to white, not black, and
    # must not stop the portrait from being analyzed.
    padded = Image.new("RGBA", (portrait.width + 80, portrait.height + 80), (0, 0, 0, 0))
    padded.paste(portrait, (40, 40))
    buffer = io.BytesIO()
    padded.save(buffer, format="PNG")

    response = post_image(real_client, buffer.getvalue(), headers=AUTH, filename="portrait.png")

    assert response.status_code == 200
    assert response.json()["status"] == 1
    assert 35 <= response.json()["data"]["age"] <= 55
