"""Pydantic models used for request validation and API documentation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

SUCCESS_MESSAGE = "Age detected successfully."


class AgeData(BaseModel):
    age: int = Field(
        ge=0,
        le=120,
        description="Estimated apparent age of the person in whole years (model range 0-80).",
    )


class AgeResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"status": 1, "message": SUCCESS_MESSAGE, "data": {"age": 32}},
                {
                    "status": 0,
                    "message": "No face detected in the image.",
                    "data": None,
                },
            ]
        }
    )

    status: int = Field(
        ge=0,
        le=1,
        description=(
            "Application-level result: 1 when exactly one usable face was found and an "
            "age was estimated; 0 when the image or face is invalid for any reason. "
            "Invalid images and faces still return HTTP 200."
        ),
    )
    message: str = Field(
        description=(
            "'Age detected successfully.' when status is 1. When status is 0, a "
            "human-readable reason such as 'No face detected in the image.'"
        )
    )
    data: AgeData | None = Field(
        default=None,
        description='`{"age": <int>}` when status is 1; `null` when status is 0.',
    )


class ErrorDetail(BaseModel):
    code: str
    message: str


class ValidationIssue(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
    details: list[ValidationIssue] | None = None
