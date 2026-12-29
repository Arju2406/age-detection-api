"""Environment-based configuration for the service."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field


class ConfigError(ValueError):
    """Raised when the service is misconfigured."""


_TOKEN_MIN_LENGTH = 32
_TOKEN_HELP = 'Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"'


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer.") from exc


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number.") from exc
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be a finite number.")
    return value


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true or false.")


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings.

    The API token is excluded from ``repr`` so it cannot leak into logs that
    accidentally format the settings object.
    """

    api_token: str = field(repr=False)

    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_image_dimension: int = 8_000
    analysis_max_dimension: int = 1_600

    face_score_threshold: float = 0.7
    min_face_size: int = 48
    allow_multiple_faces: bool = False

    max_concurrent_inferences: int = 2
    docs_enabled: bool = True
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if not isinstance(self.api_token, str) or len(self.api_token) < _TOKEN_MIN_LENGTH:
            raise ConfigError(
                f"API_TOKEN must be at least {_TOKEN_MIN_LENGTH} characters long. {_TOKEN_HELP}"
            )
        if any(char.isspace() for char in self.api_token):
            raise ConfigError("API_TOKEN must not contain whitespace.")

        if not 1_024 <= self.max_upload_bytes <= 100 * 1024 * 1024:
            raise ConfigError("MAX_UPLOAD_BYTES must be between 1024 and 104857600.")
        if not 10_000 <= self.max_image_pixels <= 50_000_000:
            raise ConfigError("MAX_IMAGE_PIXELS must be between 10000 and 50000000.")
        if not 128 <= self.max_image_dimension <= 20_000:
            raise ConfigError("MAX_IMAGE_DIMENSION must be between 128 and 20000.")
        if not 512 <= self.analysis_max_dimension <= 4_096:
            raise ConfigError("ANALYSIS_MAX_DIMENSION must be between 512 and 4096.")

        if (
            not math.isfinite(self.face_score_threshold)
            or not 0.1 <= self.face_score_threshold <= 0.99
        ):
            raise ConfigError("FACE_SCORE_THRESHOLD must be a finite number between 0.1 and 0.99.")
        if not 16 <= self.min_face_size <= 2_048:
            raise ConfigError("MIN_FACE_SIZE must be between 16 and 2048.")
        if self.min_face_size > self.analysis_max_dimension:
            raise ConfigError("MIN_FACE_SIZE must not exceed ANALYSIS_MAX_DIMENSION.")

        if not 1 <= self.max_concurrent_inferences <= 16:
            raise ConfigError("MAX_CONCURRENT_INFERENCES must be between 1 and 16.")
        if self.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
            raise ConfigError("LOG_LEVEL must be one of CRITICAL, ERROR, WARNING, INFO, DEBUG.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        values = os.environ if env is None else env

        token = (values.get("API_TOKEN") or "").strip()
        if not token:
            raise ConfigError(f"API_TOKEN is required. {_TOKEN_HELP}")

        log_level = (values.get("LOG_LEVEL") or "").strip().upper() or "INFO"

        return cls(
            api_token=token,
            max_upload_bytes=_env_int(values, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
            max_image_pixels=_env_int(values, "MAX_IMAGE_PIXELS", 25_000_000),
            max_image_dimension=_env_int(values, "MAX_IMAGE_DIMENSION", 8_000),
            analysis_max_dimension=_env_int(values, "ANALYSIS_MAX_DIMENSION", 1_600),
            face_score_threshold=_env_float(values, "FACE_SCORE_THRESHOLD", 0.7),
            min_face_size=_env_int(values, "MIN_FACE_SIZE", 48),
            allow_multiple_faces=_env_bool(values, "ALLOW_MULTIPLE_FACES", False),
            max_concurrent_inferences=_env_int(values, "MAX_CONCURRENT_INFERENCES", 2),
            docs_enabled=_env_bool(values, "DOCS_ENABLED", True),
            log_level=log_level,
        )
