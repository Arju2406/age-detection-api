"""Shared pytest fixtures and deterministic fake detector."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray
from PIL import Image

from app.api import create_app
from app.config import Settings

TEST_TOKEN = "test-static-token-0123456789abcdefghijklmnopqrstuvwxyz"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
PORTRAIT_PATH = FIXTURES / "portrait.jpg"


class FakeDetector:
    """Stands in for the model pipeline so API tests stay deterministic."""

    def __init__(self, age: int = 32) -> None:
        self.age = age
        self.error: Exception | None = None
        self.calls = 0
        self.last_rgb: NDArray[np.uint8] | None = None
        self.last_settings: Settings | None = None

    def estimate_age(self, rgb: NDArray[np.uint8], settings: Settings) -> int:
        self.calls += 1
        self.last_rgb = rgb
        self.last_settings = settings
        if self.error is not None:
            raise self.error
        return self.age


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"api_token": TEST_TOKEN}
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def make_image_bytes(
    *,
    format: str = "PNG",
    size: tuple[int, int] = (320, 320),
    mode: str = "RGB",
    color: object = (240, 240, 240),
    exif_orientation: int | None = None,
) -> bytes:
    image = Image.new(mode, size, color)
    buffer = io.BytesIO()
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        image.save(buffer, format=format, exif=exif)
    else:
        image.save(buffer, format=format)
    return buffer.getvalue()


def make_animated_webp() -> bytes:
    frames = [
        Image.new("RGB", (64, 64), (255, 0, 0)),
        Image.new("RGB", (64, 64), (0, 255, 0)),
    ]
    buffer = io.BytesIO()
    frames[0].save(
        buffer,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    return buffer.getvalue()


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def fake_detector() -> FakeDetector:
    return FakeDetector(age=32)


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture
def client(settings: Settings, fake_detector: FakeDetector) -> Iterator[TestClient]:
    app = create_app(settings=settings, detector=fake_detector)
    with TestClient(app) as test_client:
        yield test_client


def post_image(
    client: TestClient,
    data: bytes,
    *,
    headers: dict[str, str] | None = None,
    field: str = "image",
    filename: str = "photo.jpg",
    content_type: str = "image/jpeg",
):
    return client.post(
        "/v1/age",
        headers=headers,
        files={field: (filename, data, content_type)},
    )
