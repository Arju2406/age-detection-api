# Age Detection API

A small, self-hosted FastAPI service that estimates the apparent age of the person in an image. It accepts a **JPEG, PNG, or WebP** upload, requires a **static API token**, and runs local, bundled models: YuNet for face detection, dlib's five-point model for alignment, and dlib's ResNet-10 age model through ONNX Runtime. No image or result is sent to a third party, and uploads are never stored.

- Endpoint: `POST /v1/age`
- Auth: `Authorization: Bearer <API_TOKEN>` (also accepts `X-API-Key: <API_TOKEN>`)
- Input: multipart form field named `image`
- Runtime: Python 3.12, deployed as a native Render web service (no Docker required)
- Models: about 20 MB total, CPU-only, checksum-verified at startup

## Response contract

| Situation | HTTP status | Body |
| --- | --- | --- |
| One usable face found | `200` | `{"status": 1, "message": "Age detected successfully.", "data": {"age": 32}}` |
| Invalid image, no face, multiple faces, face too small, or unreadable face | `200` | `{"status": 0, "message": "<reason>", "data": null}` |
| Missing or wrong token | `401` | `{"error": {"code": "unauthorized", "message": "Missing or invalid API token."}}` |
| Missing `image` field or wrong field name | `422` | `{"error": {"code": "invalid_request", ...}, "details": [...]}` |
| Upload larger than `MAX_UPLOAD_BYTES` | `413` | `{"error": {"code": "file_too_large", ...}}` |
| Unexpected server failure | `500` | `{"error": {"code": "internal_error", ...}}` |

Only `status: 1` means an age was estimated. On success, `message` is always `"Age detected successfully."`. Invalid images and invalid faces are **not** HTTP errors: they return HTTP `200` with `status: 0`, a human-readable `message`, and `data: null`. The success response contains exactly the keys `status`, `message`, and `data`, and `data` contains only `age` (a whole number from `0` to `80`).

## Quick start

Requires Python 3.12 and a generated static token of at least 32 characters.

### Windows (PowerShell)

```powershell
cd C:\Users\sanka\age-detection-api
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

$token = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:API_TOKEN = $token
Write-Output "Token: $token"

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Linux / macOS

```bash
cd age-detection-api
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
echo "Token: $API_TOKEN"

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Keep the token somewhere safe; clients must send the same value. The app refuses to start if `API_TOKEN` is missing, shorter than 32 characters, or contains whitespace. There is no insecure default. `.env.example` documents every environment variable; export them in your shell or set them in your hosting dashboard (the app does not load `.env` files by itself).

Interactive docs are at `http://localhost:8000/docs` while the server is running.

## Calling the API

### curl

```bash
curl -s http://localhost:8000/v1/age \
  -H "Authorization: Bearer $API_TOKEN" \
  -F "image=@photo.jpg"
```

Windows PowerShell:

```powershell
curl.exe -s http://localhost:8000/v1/age -H "Authorization: Bearer $env:API_TOKEN" -F "image=@C:\path\to\photo.jpg"
```

### Python

```python
import os
import httpx

with open("photo.jpg", "rb") as handle:
    response = httpx.post(
        "http://localhost:8000/v1/age",
        headers={"Authorization": f"Bearer {os.environ['API_TOKEN']}"},
        files={"image": ("photo.jpg", handle, "image/jpeg")},
        timeout=30,
    )
response.raise_for_status()
result = response.json()

if result["status"] == 1:
    print("Estimated age:", result["data"]["age"])
else:
    print("Not processed:", result["message"])
```

### Successful response

```json
{
  "status": 1,
  "message": "Age detected successfully.",
  "data": { "age": 32 }
}
```

### Invalid image or face response

```json
{
  "status": 0,
  "message": "No face detected in the image.",
  "data": null
}
```

Both responses use HTTP `200`. Check the JSON `status`, not just the HTTP status code. A `status: 0` response never contains an `age`; clients should treat it as "no estimate available".

### Status `0` messages

| `message` | When |
| --- | --- |
| `The uploaded image is empty.` | Zero-byte upload. |
| `The uploaded file is not a valid image.` | Bytes are corrupt, truncated, or not a recognized image. |
| `Unsupported image format. Send a JPEG, PNG, or WebP image.` | Valid image in another format (GIF, BMP, TIFF, etc.) or another file type such as PDF. |
| `Animated images are not supported.` | Animated WebP or APNG (or any multi-frame image). |
| `The image dimensions exceed the allowed limits.` | Pixel count or width/height exceeds `MAX_IMAGE_PIXELS` / `MAX_IMAGE_DIMENSION`. |
| `No face detected in the image.` | No detection reached `FACE_SCORE_THRESHOLD` (or the image is too small to contain a face). |
| `The detected face is too small. The face must be at least <N> pixels wide and tall.` | A face was found but is smaller than `MIN_FACE_SIZE` in the analysis-sized image. |
| `Multiple faces detected. Send an image containing only one person.` | More than one usable face was found while `ALLOW_MULTIPLE_FACES=false`. |
| `A valid face could not be processed in the image.` | Face landmarks or the aligned face chip were invalid or could not be extracted. |
| `A valid age estimate could not be produced for the detected face.` | The age model returned an unusable probability distribution. |

If `ALLOW_MULTIPLE_FACES=true`, the largest usable face is estimated and smaller faces are ignored instead of returning `Multiple faces detected`.

### HTTP errors

```json
{
  "error": { "code": "unauthorized", "message": "Missing or invalid API token." }
}
```

| HTTP | `error.code` | When |
| --- | --- | --- |
| `401` | `unauthorized` | Missing, malformed, or wrong static token. Tokens in query strings are not accepted. |
| `404` | `not_found` | Unknown route. |
| `405` | `method_not_allowed` | Wrong HTTP method (for example `GET /v1/age`). |
| `413` | `file_too_large` | Upload exceeds `MAX_UPLOAD_BYTES`. |
| `422` | `invalid_request` | Multipart field `image` is missing or the request is malformed. |
| `500` | `internal_error` | Unexpected server error; details are logged server-side and not returned. |

Request-validation errors also include a `details` array, for example
`[{"field": "image", "message": "Field required"}]`. Error bodies never include the submitted image or the token.

Every response includes `X-Request-ID` (echoing a valid `X-Request-ID` request header, otherwise a generated ID). `/v1/*` responses also send `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. `GET /healthz` is unauthenticated and returns `{"status": "ok"}` for liveness probes.

## How it works

1. **Auth:** every `/v1/age` request must carry the static token in `Authorization: Bearer <token>` or `X-API-Key: <token>`. Comparison is constant-time.
2. **Decode and normalize:** bytes are sniffed by Pillow as JPEG, PNG, or WebP (filename and multipart `Content-Type` are ignored). Header size checks run before pixels are decoded. Animated or multi-frame images are rejected. EXIF orientation is applied, transparency is flattened onto white, non-RGB modes are converted to RGB, and images longer than `ANALYSIS_MAX_DIMENSION` on either side are proportionally downscaled (default longest side: 1600 px).
3. **Detect:** YuNet (OpenCV) finds faces at `FACE_SCORE_THRESHOLD` (default `0.7`). Detections are clipped to the image. A face must be at least `MIN_FACE_SIZE` (default `48` px) wide and tall in the analysis-sized image. No usable face → `no_face` or `face_too_small`. More than one usable face → `multiple_faces` unless `ALLOW_MULTIPLE_FACES=true`, in which case the largest face (ties broken by detector score) is used.
4. **Align:** dlib's five-point landmark predictor locates the eyes and mouth; dlib extracts a 64×64, 20%-padded, upright RGB face chip.
5. **Estimate:** dlib's ResNet-10 age model runs on ONNX Runtime and outputs probabilities for 81 age classes. The expected age, using weights `0.25, 1, 2, …, 80`, is rounded half-up to a whole year. The model's range is `0–80`.
6. **Store:** nothing. The image stays in the request body/memory and is discarded after the response. Logs contain request ID, status, internal outcome code, byte count, and duration — no filenames, bytes, tokens, or estimated age.

The face detector uses a per-thread YuNet instance; age inference runs under a small lock around the dlib predictor and ONNX session. `MAX_CONCURRENT_INFERENCES` caps how many decodes/inferences run at once per worker; extra requests wait for a slot.

## Configuration

All settings are environment variables. Invalid values stop the service at startup with a clear `ConfigError`.

| Variable | Default | Description |
| --- | --- | --- |
| `API_TOKEN` | required | Static token, 32+ characters, no whitespace. Excluded from `repr`/logs. |
| `MAX_UPLOAD_BYTES` | `10485760` (10 MiB) | Maximum upload size; range 1 KiB–100 MiB. |
| `MAX_IMAGE_PIXELS` | `25000000` | Maximum decoded image pixels (25 MP); range 10,000–50,000,000. |
| `MAX_IMAGE_DIMENSION` | `8000` | Maximum image width or height in pixels; range 128–20,000. |
| `ANALYSIS_MAX_DIMENSION` | `1600` | Longest side after proportional downscaling before analysis; range 512–4096. |
| `FACE_SCORE_THRESHOLD` | `0.7` | Minimum YuNet face confidence; range 0.1–0.99. Lower finds more faces (and more false positives). |
| `MIN_FACE_SIZE` | `48` | Minimum face width and height in analysis pixels; range 16–2048, and must not exceed `ANALYSIS_MAX_DIMENSION`. |
| `ALLOW_MULTIPLE_FACES` | `false` | `false`: more than one usable face returns `status: 0`. `true`: estimate the largest usable face. |
| `MAX_CONCURRENT_INFERENCES` | `2` | Per-worker cap on concurrent decodes/inferences; range 1–16. |
| `DOCS_ENABLED` | `true` | Set to `false` to disable `/docs` and `/openapi.json`. |
| `LOG_LEVEL` | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO`, or `DEBUG`. |

A valid token with whitespace around it from the environment is trimmed; whitespace inside the token is rejected.

## Deploying on Render

The repository includes `render.yaml` for a native Python web service (Python 3.12.6, no Docker):

| Setting | Value |
| --- | --- |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/healthz` |
| Environment | `API_TOKEN` (secret, set in dashboard), `PYTHON_VERSION=3.12.6` |

Push the project to a Git repository, create a **Blueprint** (or Web Service) in Render pointing at it, and set `API_TOKEN` to a freshly generated secret. The endpoint becomes `POST https://<service-name>.onrender.com/v1/age`.

`render.yaml` applies Render-free-friendly limits: 8 MiB uploads, 8 MP images, 1280 px analysis size, one concurrent inference. A Render Free instance has 0.1 CPU and 512 MB RAM, spins down after 15 minutes without traffic, and wakes slowly on the next request (model loading is part of cold start). Use a paid instance for production traffic. The bundled models are about 20 MB; there are no runtime model downloads.

Keep `.env` out of version control, terminate TLS at Render or your proxy, and rotate the static token by changing `API_TOKEN` and redeploying. Keep the token server-side: call this API from your backend, not directly from browser or mobile client code where the static token could be extracted. The app has no per-client rate limiting, quotas, or audit log; add those at your API gateway if needed. CORS is not enabled.

## Accuracy and responsible use

- **Age is an estimate, not a fact.** The model predicts apparent age from a 64×64 aligned face chip. Accuracy varies with age group, pose, expression, lighting, occlusion (beard, moustache, glasses), image quality, filters, and demographic factors; children, teenagers, and elderly people are especially error-prone. Typical errors are several years, and individual errors of 10 years or more are common. The model's output range is capped at 80. Do not present results as verified age.
- **Do not use it as the sole basis for high-impact decisions.** Age-restricted access, age verification, hiring, housing, credit, insurance, healthcare, education, immigration, or legal decisions need appropriate human review and compliant verification methods. This API is a heuristic screening tool.
- **Biometric and privacy law applies.** Face images and estimated age can be personal or biometric data. Depending on where you and your users are (for example GDPR, BIPA, COPPA, CCPA/CPRA), you may need consent, notices, retention limits, a lawful basis, and a Data Protection Impact Assessment. The service stores nothing, but your application still needs a lawful pipeline around it.
- **Bias and fairness.** Models trained on limited datasets can perform unevenly across skin tones, genders, ages, and ethnicities. Evaluate on a labeled sample that represents your users before rollout, and monitor for disparate error rates.
- **Detection limits.** Very small faces (below `MIN_FACE_SIZE`), extreme profile or occluded faces, heavy filters, illustrated faces, and unusual orientations may return `status: 0`. Group photos return `status: 0` by default. Blurry faces may still produce a confident-looking but wrong age; the API does not measure image sharpness.
- **Fail closed.** Treat anything other than `status: 1` (including timeouts and HTTP errors) as "no estimate".

## Models and licenses

| File | Role | License |
| --- | --- | --- |
| `app/models/face_detection_yunet_2026may.onnx` | YuNet face detection (OpenCV Zoo) | MIT |
| `app/models/shape_predictor_5_face_landmarks.dat` | dlib five-point face landmarks | CC0 1.0 |
| `app/models/age-v1.onnx` | dlib ResNet-10 age model (Cydral Technology), ONNX conversion | CC0 1.0 |

Exact sources, sizes, hashes, and license notices are in [`app/models/README.md`](app/models/README.md) and `app/models/licenses/`. The model files are part of this repository and are verified by SHA-256 at startup. Runtime dependencies are FastAPI (MIT), Pydantic (MIT), Uvicorn (BSD), Pillow (HPND), NumPy (BSD), ONNX Runtime (MIT), OpenCV (Apache-2.0), and dlib (Boost Software License; `dlib-bin` wheel). Review the upstream licenses and model cards yourself before commercial use; this is not legal advice.

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The suite covers the exact success/failure JSON contract, both auth headers, 401/404/405/413/422/500 handling, request IDs, config parsing, image sniffing, EXIF orientation, transparency flattening, animated-image rejection, size limits, face-selection policy, and real-model smoke tests (public-domain portrait, blank/non-portrait images, two-face rejection, minimum face size, score threshold). The real-model tests use `tests/fixtures/portrait.jpg`; see [`tests/fixtures/README.md`](tests/fixtures/README.md) for attribution.

## Project layout

```text
app/
  api.py          FastAPI app factory, request-ID middleware, /v1/age route
  auth.py         Static bearer / X-API-Key token check
  config.py       Environment settings and validation
  detection.py    YuNet + dlib alignment + ONNX age model
  errors.py       Uniform error handlers and the status=0 exception
  imaging.py      Image decoding, validation, normalization, downscaling
  main.py         ASGI entry point (uvicorn app.main:app)
  schemas.py      Pydantic response/error models
  models/         Bundled model files, notices, and model README
tests/            Pytest suite and the public-domain portrait fixture
.env.example      Every environment variable with defaults
render.yaml       Native Render web service definition
requirements.txt  Pinned runtime dependencies
```
