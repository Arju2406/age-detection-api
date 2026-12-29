"""Image decoding and normalization tests."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.errors import AgeCheckError
from app.imaging import decode_image
from tests.conftest import make_animated_webp, make_image_bytes, make_settings


@pytest.mark.parametrize(
    ("format", "expected_format"),
    [("JPEG", "jpeg"), ("PNG", "png"), ("WEBP", "webp")],
)
def test_decodes_supported_formats(format: str, expected_format: str) -> None:
    decoded = decode_image(make_image_bytes(format=format, size=(210, 140)), make_settings())

    assert decoded.format == expected_format
    assert decoded.width == 210
    assert decoded.height == 140
    assert decoded.rgb.shape == (140, 210, 3)
    assert decoded.rgb.dtype == np.uint8
    assert decoded.rgb.flags["C_CONTIGUOUS"]


def test_exif_orientation_is_applied_before_analysis() -> None:
    # Stored pixels are 200x100, with EXIF orientation 6 (rotate 90 degrees CW).
    # The upright image must be 100 wide by 200 tall.
    data = make_image_bytes(format="JPEG", size=(200, 100), exif_orientation=6)

    decoded = decode_image(data, make_settings())

    assert (decoded.width, decoded.height) == (100, 200)
    assert decoded.rgb.shape == (200, 100, 3)


def test_alpha_transparency_is_flattened_onto_white() -> None:
    image = Image.new("RGBA", (80, 40), (0, 0, 0, 0))
    red = Image.new("RGBA", (40, 40), (255, 0, 0, 255))
    image.paste(red, (0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    decoded = decode_image(buffer.getvalue(), make_settings())
    rgb = decoded.rgb

    assert rgb.shape == (40, 80, 3)
    assert rgb[:, :38].tolist() == [[[255, 0, 0]] * 38] * 40
    assert (rgb[:, 50:] == 255).all()


def test_palette_transparency_is_flattened_onto_white() -> None:
    image = Image.new("P", (32, 32), 0)
    image.putpalette([0, 0, 0] + [255, 0, 0] * 255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", transparency=0)

    decoded = decode_image(buffer.getvalue(), make_settings())

    assert (decoded.rgb == 255).all()


def test_large_image_is_downscaled_preserving_aspect_ratio() -> None:
    data = make_image_bytes(format="PNG", size=(2000, 1000), color=(30, 60, 90))

    decoded = decode_image(data, make_settings(analysis_max_dimension=1024))

    assert (decoded.width, decoded.height) == (1024, 512)
    assert decoded.rgb.shape == (512, 1024, 3)


def test_small_image_is_not_upscaled() -> None:
    decoded = decode_image(
        make_image_bytes(format="PNG", size=(320, 240)), make_settings(analysis_max_dimension=1600)
    )

    assert (decoded.width, decoded.height) == (320, 240)


def test_pixel_limit_is_enforced() -> None:
    # 150 x 150 = 22,500 pixels, above the configured 10,000-pixel cap.
    data = make_image_bytes(format="PNG", size=(150, 150))

    with pytest.raises(AgeCheckError) as raised:
        decode_image(data, make_settings(max_image_pixels=10_000))

    assert raised.value.code == "image_too_large"
    assert raised.value.message == "The image dimensions exceed the allowed limits."


def test_dimension_limit_is_enforced() -> None:
    data = make_image_bytes(format="PNG", size=(129, 64))

    with pytest.raises(AgeCheckError) as raised:
        decode_image(
            data,
            make_settings(max_image_dimension=128, max_image_pixels=50_000_000),
        )

    assert raised.value.code == "image_too_large"


def test_empty_bytes_are_rejected() -> None:
    with pytest.raises(AgeCheckError) as raised:
        decode_image(b"", make_settings())

    assert raised.value.code == "empty_image"
    assert raised.value.message == "The uploaded image is empty."


def test_corrupt_bytes_are_rejected_as_invalid_image() -> None:
    with pytest.raises(AgeCheckError) as raised:
        decode_image(b"not an image", make_settings())

    assert raised.value.code == "invalid_image"
    assert raised.value.message == "The uploaded file is not a valid image."


def test_truncated_jpeg_is_rejected_as_invalid_image() -> None:
    data = make_image_bytes(format="JPEG", size=(800, 800), color=(10, 120, 230))[:100]

    with pytest.raises(AgeCheckError) as raised:
        decode_image(data, make_settings())

    assert raised.value.code == "invalid_image"


def test_static_gif_is_rejected_as_unsupported() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (48, 48), (1, 2, 3)).save(buffer, format="GIF")

    with pytest.raises(AgeCheckError) as raised:
        decode_image(buffer.getvalue(), make_settings())

    assert raised.value.code == "unsupported_image"
    assert raised.value.message == "Unsupported image format. Send a JPEG, PNG, or WebP image."


def test_animated_webp_is_rejected() -> None:
    with pytest.raises(AgeCheckError) as raised:
        decode_image(make_animated_webp(), make_settings())

    assert raised.value.code == "animated_image"
    assert raised.value.message == "Animated images are not supported."


def test_animated_png_is_rejected() -> None:
    frames = [
        Image.new("RGB", (32, 32), (255, 0, 0)),
        Image.new("RGB", (32, 32), (0, 255, 0)),
    ]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="PNG", save_all=True, append_images=frames[1:], duration=100)

    with pytest.raises(AgeCheckError) as raised:
        decode_image(buffer.getvalue(), make_settings())

    assert raised.value.code == "animated_image"


def test_cmyk_jpeg_is_converted_to_rgb() -> None:
    buffer = io.BytesIO()
    Image.new("CMYK", (64, 48), (0, 255, 255, 0)).save(buffer, format="JPEG")

    decoded = decode_image(buffer.getvalue(), make_settings())

    assert decoded.rgb.shape == (48, 64, 3)
    assert decoded.rgb.dtype == np.uint8
