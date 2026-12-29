"""Configuration parsing and validation tests."""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings
from tests.conftest import TEST_TOKEN, make_settings


def test_token_is_required() -> None:
    with pytest.raises(ConfigError, match="API_TOKEN is required"):
        Settings.from_env({})


def test_from_env_uses_documented_defaults() -> None:
    settings = Settings.from_env({"API_TOKEN": TEST_TOKEN})

    assert settings.api_token == TEST_TOKEN
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.max_image_pixels == 25_000_000
    assert settings.max_image_dimension == 8_000
    assert settings.analysis_max_dimension == 1_600
    assert settings.face_score_threshold == 0.7
    assert settings.min_face_size == 48
    assert settings.allow_multiple_faces is False
    assert settings.max_concurrent_inferences == 2
    assert settings.docs_enabled is True
    assert settings.log_level == "INFO"


def test_from_env_parses_overrides() -> None:
    settings = Settings.from_env(
        {
            "API_TOKEN": f"  {TEST_TOKEN}  ",
            "MAX_UPLOAD_BYTES": "2048",
            "MAX_IMAGE_PIXELS": "50000000",
            "MAX_IMAGE_DIMENSION": "12000",
            "ANALYSIS_MAX_DIMENSION": "1024",
            "FACE_SCORE_THRESHOLD": "0.82",
            "MIN_FACE_SIZE": "64",
            "ALLOW_MULTIPLE_FACES": "yes",
            "MAX_CONCURRENT_INFERENCES": "4",
            "DOCS_ENABLED": "off",
            "LOG_LEVEL": "debug",
        }
    )

    assert settings.api_token == TEST_TOKEN
    assert settings.max_upload_bytes == 2048
    assert settings.max_image_pixels == 50_000_000
    assert settings.max_image_dimension == 12_000
    assert settings.analysis_max_dimension == 1024
    assert settings.face_score_threshold == 0.82
    assert settings.min_face_size == 64
    assert settings.allow_multiple_faces is True
    assert settings.max_concurrent_inferences == 4
    assert settings.docs_enabled is False
    assert settings.log_level == "DEBUG"


def test_token_is_excluded_from_repr() -> None:
    settings = make_settings()

    assert TEST_TOKEN not in repr(settings)
    assert TEST_TOKEN not in str(settings)


def test_blank_env_token_is_required() -> None:
    with pytest.raises(ConfigError, match="API_TOKEN is required"):
        Settings.from_env({"API_TOKEN": "   "})


@pytest.mark.parametrize(
    ("token", "message"),
    [
        ("", "API_TOKEN must be at least 32 characters"),
        ("short", "API_TOKEN must be at least 32 characters"),
        ("a" * 31, "API_TOKEN must be at least 32 characters"),
        ("a" * 31 + " b", "API_TOKEN must not contain whitespace"),
        ("a" * 16 + "\t" + "b" * 16, "API_TOKEN must not contain whitespace"),
    ],
)
def test_bad_tokens_are_rejected(token: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings(api_token=token)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_upload_bytes": 1023}, "MAX_UPLOAD_BYTES"),
        ({"max_upload_bytes": 100 * 1024 * 1024 + 1}, "MAX_UPLOAD_BYTES"),
        ({"max_image_pixels": 9_999}, "MAX_IMAGE_PIXELS"),
        ({"max_image_pixels": 50_000_001}, "MAX_IMAGE_PIXELS"),
        ({"max_image_dimension": 127}, "MAX_IMAGE_DIMENSION"),
        ({"max_image_dimension": 20_001}, "MAX_IMAGE_DIMENSION"),
        ({"analysis_max_dimension": 511}, "ANALYSIS_MAX_DIMENSION"),
        ({"analysis_max_dimension": 4_097}, "ANALYSIS_MAX_DIMENSION"),
        ({"face_score_threshold": 0.09}, "FACE_SCORE_THRESHOLD"),
        ({"face_score_threshold": 1.0}, "FACE_SCORE_THRESHOLD"),
        ({"face_score_threshold": float("nan")}, "FACE_SCORE_THRESHOLD"),
        ({"min_face_size": 15}, "MIN_FACE_SIZE"),
        ({"min_face_size": 2_049}, "MIN_FACE_SIZE"),
        ({"min_face_size": 2_000, "analysis_max_dimension": 1_024}, "MIN_FACE_SIZE"),
        ({"max_concurrent_inferences": 0}, "MAX_CONCURRENT_INFERENCES"),
        ({"max_concurrent_inferences": 17}, "MAX_CONCURRENT_INFERENCES"),
        ({"log_level": "TRACE"}, "LOG_LEVEL"),
    ],
)
def test_out_of_range_settings_are_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        make_settings(**overrides)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"MAX_UPLOAD_BYTES": "many"}, "MAX_UPLOAD_BYTES must be an integer"),
        ({"FACE_SCORE_THRESHOLD": "high"}, "FACE_SCORE_THRESHOLD must be a number"),
        ({"FACE_SCORE_THRESHOLD": "nan"}, "FACE_SCORE_THRESHOLD must be a finite number"),
        ({"FACE_SCORE_THRESHOLD": "inf"}, "FACE_SCORE_THRESHOLD must be a finite number"),
        ({"ALLOW_MULTIPLE_FACES": "maybe"}, "ALLOW_MULTIPLE_FACES must be true or false"),
        ({"DOCS_ENABLED": "2"}, "DOCS_ENABLED must be true or false"),
    ],
)
def test_malformed_env_values_are_rejected(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env({"API_TOKEN": TEST_TOKEN, **env})


def test_blank_values_fall_back_to_defaults() -> None:
    settings = Settings.from_env(
        {"API_TOKEN": TEST_TOKEN, "MAX_UPLOAD_BYTES": " ", "LOG_LEVEL": " "}
    )

    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.log_level == "INFO"
