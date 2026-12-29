"""Image decoding, validation, and normalization for age estimation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings
from .errors import AgeCheckError

_ALLOWED_FORMATS: dict[str, str] = {
    "JPEG": "jpeg",
    "PNG": "png",
    "WEBP": "webp",
}

_WHITE = (255, 255, 255, 255)


@dataclass(frozen=True, slots=True)
class DecodedImage:
    """A validated, EXIF-corrected, RGB image ready for analysis."""

    rgb: NDArray[np.uint8]
    format: str
    width: int
    height: int


def decode_image(data: bytes, settings: Settings) -> DecodedImage:
    """Decode uploaded bytes into a bounded RGB array.

    The file type is identified from its bytes by Pillow, never from the
    filename or multipart ``Content-Type``. Orientation metadata is applied,
    transparency is flattened onto white, and images longer than
    ``ANALYSIS_MAX_DIMENSION`` on either side are downscaled.

    Raises:
        AgeCheckError: The bytes are empty, unsupported, animated, corrupt, or
            exceed the configured image limits. These are HTTP 200 / status 0
            outcomes rather than request errors.
    """

    if not data:
        raise AgeCheckError("empty_image", "The uploaded image is empty.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                image_format = _ALLOWED_FORMATS.get((image.format or "").upper())
                if image_format is None:
                    raise AgeCheckError(
                        "unsupported_image",
                        "Unsupported image format. Send a JPEG, PNG, or WebP image.",
                    )

                if getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) > 1:
                    raise AgeCheckError("animated_image", "Animated images are not supported.")

                width, height = image.size
                if width <= 0 or height <= 0:
                    raise AgeCheckError("invalid_image", "The uploaded file is not a valid image.")
                if (
                    width * height > settings.max_image_pixels
                    or max(width, height) > settings.max_image_dimension
                ):
                    raise AgeCheckError(
                        "image_too_large",
                        "The image dimensions exceed the allowed limits.",
                    )

                # Decode only after the header-level checks above have passed.
                image.load()
                oriented = ImageOps.exif_transpose(image)
                rgb_image = _to_rgb_on_white(oriented)
                rgb_image = _downscale(rgb_image, settings.analysis_max_dimension)
                rgb = np.array(rgb_image, dtype=np.uint8, order="C", copy=True)
    except AgeCheckError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        raise AgeCheckError("invalid_image", "The uploaded file is not a valid image.") from None

    return DecodedImage(rgb=rgb, format=image_format, width=rgb.shape[1], height=rgb.shape[0])


def _to_rgb_on_white(image: Image.Image) -> Image.Image:
    """Convert any Pillow mode to RGB, flattening transparency onto white."""

    has_alpha = "A" in image.getbands() or (image.mode == "P" and "transparency" in image.info)
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, _WHITE)
        return Image.alpha_composite(background, rgba).convert("RGB")
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def _downscale(image: Image.Image, max_dimension: int) -> Image.Image:
    """Shrink the longest side to ``max_dimension``, preserving aspect ratio."""

    width, height = image.size
    longest = max(width, height)
    if longest <= max_dimension:
        return image
    scale = max_dimension / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)
