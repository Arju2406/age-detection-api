"""API contract, authentication, and error-handling tests."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import create_app
from app.errors import AgeCheckError
from tests.conftest import (
    TEST_TOKEN,
    FakeDetector,
    make_animated_webp,
    make_image_bytes,
    make_settings,
    post_image,
)


def test_valid_image_returns_exact_success_contract(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_detector: FakeDetector,
) -> None:
    data = make_image_bytes(format="JPEG")
    response = post_image(client, data, headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {
        "status": 1,
        "message": "Age detected successfully.",
        "data": {"age": 32},
    }
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-request-id"]
    assert fake_detector.calls == 1
    assert fake_detector.last_rgb is not None
    assert fake_detector.last_rgb.shape == (320, 320, 3)
    assert fake_detector.last_rgb.dtype.name == "uint8"


@pytest.mark.parametrize("age", [0, 1, 17, 32, 80])
def test_success_returns_detector_age_without_extra_fields(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_detector: FakeDetector,
    age: int,
) -> None:
    fake_detector.age = age
    response = post_image(client, make_image_bytes(format="PNG"), headers=auth_headers)

    assert response.status_code == 200
    body = response.json()
    assert body == {"status": 1, "message": "Age detected successfully.", "data": {"age": age}}
    assert list(body) == ["status", "message", "data"]
    assert list(body["data"]) == ["age"]


@pytest.mark.parametrize(
    ("headers", "expected_calls"),
    [
        ({"Authorization": f"Bearer {TEST_TOKEN}"}, 1),
        ({"X-API-Key": TEST_TOKEN}, 1),
        ({"Authorization": f"Bearer {TEST_TOKEN}", "X-API-Key": "wrong"}, 1),
        ({"Authorization": "Bearer wrong-token", "X-API-Key": TEST_TOKEN}, 1),
    ],
)
def test_accepts_bearer_or_api_key(
    client: TestClient,
    fake_detector: FakeDetector,
    headers: dict[str, str],
    expected_calls: int,
) -> None:
    response = post_image(client, make_image_bytes(), headers=headers)

    assert response.status_code == 200
    assert response.json()["status"] == 1
    assert fake_detector.calls == expected_calls


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": TEST_TOKEN},
        {"Authorization": f"Basic {TEST_TOKEN}"},
        {"Authorization": "Bearer "},
        {"X-API-Key": "wrong-token"},
        {"X-API-Key": ""},
    ],
)
def test_missing_or_invalid_token_returns_401(
    client: TestClient,
    fake_detector: FakeDetector,
    headers: dict[str, str],
) -> None:
    response = post_image(client, make_image_bytes(), headers=headers)

    assert response.status_code == 401
    assert response.json() == {
        "error": {"code": "unauthorized", "message": "Missing or invalid API token."}
    }
    assert response.headers["www-authenticate"] == 'Bearer realm="age-detection-api"'
    assert response.headers["cache-control"] == "no-store"
    assert TEST_TOKEN not in response.text
    assert fake_detector.calls == 0


def test_token_in_query_string_is_not_accepted(client: TestClient) -> None:
    response = client.post(
        f"/v1/age?token={TEST_TOKEN}",
        files={"image": ("photo.png", make_image_bytes(), "image/png")},
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_face_check_error_returns_http_200_status_0(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_detector: FakeDetector,
) -> None:
    message = "Multiple faces detected. Send an image containing only one person."
    fake_detector.error = AgeCheckError("multiple_faces", message)

    response = post_image(client, make_image_bytes(), headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {"status": 0, "message": message, "data": None}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        (b"", "The uploaded image is empty."),
        (b"this is not an image at all", "The uploaded file is not a valid image."),
        (
            b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 16,
            "The uploaded file is not a valid image.",
        ),
    ],
)
def test_invalid_image_bytes_return_status_0(
    client: TestClient,
    auth_headers: dict[str, str],
    fake_detector: FakeDetector,
    payload: bytes,
    expected_message: str,
) -> None:
    response = post_image(client, payload, headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {"status": 0, "message": expected_message, "data": None}
    assert fake_detector.calls == 0


def test_truncated_jpeg_returns_status_0(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    truncated = make_image_bytes(format="JPEG", size=(640, 640), color=(120, 80, 40))[:80]

    response = post_image(client, truncated, headers=auth_headers)

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": "The uploaded file is not a valid image.",
        "data": None,
    }
    assert fake_detector.calls == 0


def test_unsupported_gif_returns_status_0(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buffer, format="GIF")

    response = post_image(client, buffer.getvalue(), headers=auth_headers, filename="photo.gif")

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": "Unsupported image format. Send a JPEG, PNG, or WebP image.",
        "data": None,
    }
    assert fake_detector.calls == 0


def test_animated_webp_returns_status_0(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    response = post_image(
        client,
        make_animated_webp(),
        headers=auth_headers,
        filename="animated.webp",
        content_type="image/webp",
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": 0,
        "message": "Animated images are not supported.",
        "data": None,
    }
    assert fake_detector.calls == 0


def test_file_bytes_are_used_instead_of_declared_content_type(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    # A valid PNG uploaded with a misleading filename and Content-Type still works.
    response = post_image(
        client,
        make_image_bytes(format="PNG"),
        headers=auth_headers,
        filename="not-really-a.txt",
        content_type="text/plain",
    )

    assert response.status_code == 200
    assert response.json()["status"] == 1
    assert fake_detector.calls == 1


def test_webp_image_is_accepted(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    response = post_image(
        client,
        make_image_bytes(format="WEBP", size=(256, 192)),
        headers=auth_headers,
        filename="photo.webp",
        content_type="image/webp",
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": 1,
        "message": "Age detected successfully.",
        "data": {"age": 32},
    }
    assert fake_detector.last_rgb is not None
    assert fake_detector.last_rgb.shape == (192, 256, 3)


def test_missing_image_field_returns_422(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    response = client.post("/v1/age", headers=auth_headers)

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == {"code": "invalid_request", "message": "Request validation failed."}
    assert body["details"] == [{"field": "image", "message": "Field required"}]
    assert fake_detector.calls == 0


def test_wrong_field_name_returns_422(
    client: TestClient, auth_headers: dict[str, str], fake_detector: FakeDetector
) -> None:
    response = post_image(
        client, make_image_bytes(), headers=auth_headers, field="file", filename="photo.png"
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_request"
    assert body["details"] == [{"field": "image", "message": "Field required"}]
    assert fake_detector.calls == 0


def test_oversized_upload_returns_413(auth_headers: dict[str, str]) -> None:
    limited = make_settings(max_upload_bytes=1024)
    detector = FakeDetector()
    app = create_app(settings=limited, detector=detector)

    with TestClient(app) as test_client:
        response = post_image(test_client, b"x" * 1025, headers=auth_headers)

    assert response.status_code == 413
    assert response.json() == {
        "error": {
            "code": "file_too_large",
            "message": "The uploaded image exceeds the 1024-byte limit.",
        }
    }
    assert detector.calls == 0


def test_upload_at_exact_size_limit_is_processed(
    auth_headers: dict[str, str],
) -> None:
    image = make_image_bytes(size=(64, 64))
    assert len(image) <= 1024
    limited = make_settings(max_upload_bytes=1024)
    app = create_app(settings=limited, detector=FakeDetector())

    with TestClient(app) as test_client:
        response = post_image(test_client, image, headers=auth_headers)

    assert response.status_code == 200
    assert response.json()["status"] == 1


def test_unexpected_error_returns_safe_500(
    auth_headers: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    class BrokenDetector:
        def estimate_age(self, rgb, settings) -> int:
            raise RuntimeError("secret internal detail")

    app = create_app(settings=make_settings(), detector=BrokenDetector())
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = post_image(test_client, make_image_bytes(), headers=auth_headers)

    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "An unexpected internal error occurred."}
    }
    assert response.headers["x-request-id"]
    assert "secret internal detail" not in response.text
    assert "secret internal detail" in caplog.text


def test_request_id_is_echoed_or_replaced(client: TestClient, auth_headers: dict[str, str]) -> None:
    accepted = client.get("/healthz", headers={"X-Request-ID": "trace-123_abc"})
    assert accepted.headers["x-request-id"] == "trace-123_abc"

    for bad in ["has spaces", "semi;colon", "x" * 65, "<script>"]:
        response = client.get("/healthz", headers={"X-Request-ID": bad})
        request_id = response.headers["x-request-id"]
        assert request_id != bad
        assert len(request_id) == 32
        assert all(character in "0123456789abcdef" for character in request_id)


def test_healthz_is_public(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_route_and_wrong_method_use_error_contract(client: TestClient) -> None:
    missing = client.get("/v1/does-not-exist")
    assert missing.status_code == 404
    assert missing.json() == {"error": {"code": "not_found", "message": "Not Found"}}

    wrong_method = client.get("/v1/age")
    assert wrong_method.status_code == 405
    assert wrong_method.json() == {
        "error": {"code": "method_not_allowed", "message": "Method Not Allowed"}
    }


def test_docs_can_be_disabled(auth_headers: dict[str, str]) -> None:
    app = create_app(settings=make_settings(docs_enabled=False), detector=FakeDetector())

    with TestClient(app) as test_client:
        assert test_client.get("/docs").status_code == 404
        assert test_client.get("/openapi.json").status_code == 404
        # The API itself is unaffected.
        assert post_image(test_client, make_image_bytes(), headers=auth_headers).status_code == 200


def test_openapi_documents_image_field_and_both_statuses(client: TestClient) -> None:
    schema_response = client.get("/openapi.json")
    assert schema_response.status_code == 200
    schema = schema_response.json()

    assert "/v1/age" in schema["paths"]
    operation = schema["paths"]["/v1/age"]["post"]
    request_schema = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    if "$ref" in request_schema:
        reference = request_schema["$ref"].removeprefix("#/components/schemas/")
        request_schema = schema["components"]["schemas"][reference]
    assert request_schema["required"] == ["image"]
    assert request_schema["properties"]["image"]["format"] == "binary"

    response_schema = schema["components"]["schemas"]["AgeResponse"]
    assert set(response_schema["properties"]) == {"status", "message", "data"}
    assert "data" in response_schema["properties"]
    # data is nullable while still always present in the serialized response.
    assert {"$ref": "#/components/schemas/AgeData"} in response_schema["properties"]["data"][
        "anyOf"
    ]
    assert {"type": "null"} in response_schema["properties"]["data"]["anyOf"]
    assert response_schema["examples"][0]["message"] == "Age detected successfully."
