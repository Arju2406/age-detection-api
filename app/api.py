"""FastAPI application factory and HTTP endpoints."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from . import __version__
from .auth import require_api_token
from .config import Settings
from .detection import MODEL_NAME, AgeDetector, YunetDlibAgeDetector
from .errors import AgeCheckError, ApiError, register_exception_handlers
from .imaging import decode_image
from .schemas import SUCCESS_MESSAGE, AgeData, AgeResponse, ErrorResponse

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_READ_CHUNK_BYTES = 1024 * 1024


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload with a hard byte cap, then close the spooled file.

    An empty file is returned as ``b""`` so the pipeline can classify it as an
    invalid image (HTTP 200 / status 0). Only oversized uploads are HTTP 413.
    """

    chunks: list[bytes] = []
    total = 0
    read_limit = max_bytes + 1

    try:
        while total < read_limit:
            chunk = await file.read(min(_READ_CHUNK_BYTES, read_limit - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    finally:
        await file.close()

    if total > max_bytes:
        raise ApiError(
            413,
            "file_too_large",
            f"The uploaded image exceeds the {max_bytes}-byte limit.",
        )
    return b"".join(chunks)


def _analyze(data: bytes, settings: Settings, detector: AgeDetector) -> int:
    """Decode the image and estimate the age; raises AgeCheckError for status 0."""

    decoded = decode_image(data, settings)
    return detector.estimate_age(decoded.rgb, settings)


def _configure_logging(level_name: str) -> None:
    """Ensure application INFO logs are visible under Uvicorn.

    Uvicorn configures only its own loggers, so an ``app`` logger without a
    handler would silently drop records. If the host (or pytest) already
    configured the root logger, let normal propagation handle it instead.
    """

    app_logger = logging.getLogger("app")
    app_logger.setLevel(level_name)
    if not app_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
        app_logger.addHandler(handler)


def create_app(
    settings: Settings | None = None,
    detector: AgeDetector | None = None,
) -> FastAPI:
    """Build the ASGI app.

    ``detector`` is injectable so tests can run deterministically without the
    real models. In normal operation it is created during application startup.
    """

    settings = settings or Settings.from_env()
    _configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.detector is None:
            app.state.detector = await run_in_threadpool(YunetDlibAgeDetector)
        app.state.inference_limiter = asyncio.Semaphore(settings.max_concurrent_inferences)
        logger.info(
            "model_ready model=%s face_score_threshold=%s min_face_size=%d allow_multiple_faces=%s",
            MODEL_NAME,
            settings.face_score_threshold,
            settings.min_face_size,
            settings.allow_multiple_faces,
        )
        yield

    docs_url = "/docs" if settings.docs_enabled else None
    openapi_url = "/openapi.json" if settings.docs_enabled else None

    app = FastAPI(
        title="Age Detection API",
        version=__version__,
        description=(
            "Estimates the apparent age of the single person in a JPEG, PNG, or WebP "
            "image using local face detection and age-estimation models. Authenticate "
            "with the static token in `Authorization: Bearer <token>` (or `X-API-Key`). "
            'A usable face returns `status: 1`, `message: "Age detected successfully."`, '
            "and `data.age`; an invalid image or face returns HTTP 200 with `status: 0`, "
            "a reason in `message`, and `data: null`. Uploads are processed in memory "
            "and never stored."
        ),
        docs_url=docs_url,
        redoc_url=None,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.detector = detector
    app.state.inference_limiter = None

    register_exception_handlers(app)

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable) -> JSONResponse:
        supplied = request.headers.get("x-request-id")
        if supplied and _REQUEST_ID_PATTERN.fullmatch(supplied):
            request_id = supplied
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if request.url.path.startswith("/v1/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.get("/healthz", tags=["operations"], summary="Liveness probe")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/v1/age",
        response_model=AgeResponse,
        tags=["age"],
        summary="Estimate the age of the person in an image",
        description=(
            "Accepts one multipart file field named `image` containing a JPEG, PNG, or "
            "WebP (single-frame, up to the configured size limits). The file type is "
            "identified from its bytes. When exactly one usable face is found, returns "
            '`status: 1`, `message: "Age detected successfully."`, and '
            '`data: {"age": <int>}`. An invalid image, no face, a too-small face, or '
            "multiple faces (by default) returns HTTP 200 with `status: 0`, a reason in "
            "`message`, and `data: null`."
        ),
        responses={
            200: {
                "model": AgeResponse,
                "description": (
                    "Processed. Check the JSON `status` field: 1 with data.age on "
                    "success, or 0 with data null on an invalid image/face."
                ),
            },
            401: {"model": ErrorResponse, "description": "Missing or invalid API token."},
            413: {"model": ErrorResponse, "description": "Upload is larger than allowed."},
            422: {"model": ErrorResponse, "description": "Multipart field `image` is missing."},
            500: {"model": ErrorResponse, "description": "Unexpected server error."},
        },
    )
    async def estimate_age(
        request: Request,
        image: Annotated[
            UploadFile,
            File(
                description=(
                    "JPEG, PNG, or WebP image of one person. Filename and declared "
                    "Content-Type are not trusted; the bytes are inspected."
                )
            ),
        ],
        _auth: Annotated[None, Depends(require_api_token)],
    ) -> AgeResponse:
        started = time.perf_counter()

        data = await _read_upload(image, settings.max_upload_bytes)

        limiter: asyncio.Semaphore = request.app.state.inference_limiter
        detector_instance: AgeDetector = request.app.state.detector
        request_id = request.state.request_id

        failure: AgeCheckError | None = None
        age: int | None = None
        async with limiter:
            try:
                age = await run_in_threadpool(_analyze, data, settings, detector_instance)
            except AgeCheckError as exc:
                failure = exc

        processing_ms = round((time.perf_counter() - started) * 1000)

        if failure is not None:
            logger.info(
                "age_check_complete request_id=%s status=0 reason=%s bytes=%d duration_ms=%d",
                request_id,
                failure.code,
                len(data),
                processing_ms,
            )
            return AgeResponse(status=0, message=failure.message, data=None)

        assert age is not None
        logger.info(
            "age_check_complete request_id=%s status=1 bytes=%d duration_ms=%d",
            request_id,
            len(data),
            processing_ms,
        )
        return AgeResponse(status=1, message=SUCCESS_MESSAGE, data=AgeData(age=age))

    return app
