"""Local face detection and age estimation.

Pipeline:
1. YuNet (OpenCV) finds faces in the normalized RGB image.
2. The largest usable face is selected, or the request is rejected when more
   than one usable face is present and ``ALLOW_MULTIPLE_FACES`` is false.
3. dlib's five-point landmark model aligns the face into a 64x64 chip.
4. dlib's ResNet-10 age model (ONNX Runtime) produces an 81-class age
   distribution; the expected value is rounded to whole years.

Everything runs locally and no upload is persisted.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import dlib
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from .config import Settings
from .errors import AgeCheckError

MODEL_NAME = "yunet-2026may+dlib-age-v1"
MODEL_DIR = Path(__file__).resolve().parent / "models"

YUNET_MODEL_FILENAME = "face_detection_yunet_2026may.onnx"
AGE_MODEL_FILENAME = "age-v1.onnx"
LANDMARK_MODEL_FILENAME = "shape_predictor_5_face_landmarks.dat"

_MODEL_SHA256 = {
    YUNET_MODEL_FILENAME: "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    AGE_MODEL_FILENAME: "4f9f0075200bd8ea6cd65ae6e6893cf820c513169382c08e82e533158358ed1c",
    LANDMARK_MODEL_FILENAME: "c4b1e9804792707d3a405c2c16a80a20269e6675021f64a41d30fffafbc41888",
}

_AGE_INPUT_SIZE = 64
_AGE_CLASSES = 81
_AGE_MAX_YEARS = 80
_CHIP_PADDING = 0.2
_LANDMARK_COUNT = 5
_YUNET_NMS_THRESHOLD = 0.3
_YUNET_TOP_K = 5000

# Must match the preprocessing recorded in the age model bundle manifest.
_AGE_RGB_MEANS = np.array([122.781998, 117.000999, 104.297997], dtype=np.float32)
_AGE_WEIGHTS = np.array([0.25, *range(1, _AGE_CLASSES)], dtype=np.float32)

_INVALID_FACE_MESSAGE = "A valid face could not be processed in the image."
_NO_ESTIMATE_MESSAGE = "A valid age estimate could not be produced for the detected face."

# OpenCV 5.x logs a harmless backend notice for the YuNet graph; keep API logs clean.
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)


class AgeDetector(Protocol):
    """Anything that can estimate an age from a normalized RGB array."""

    def estimate_age(self, rgb: NDArray[np.uint8], settings: Settings) -> int: ...


@dataclass(frozen=True, slots=True)
class _Face:
    left: int
    top: int
    right: int
    bottom: int
    score: float

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def area(self) -> int:
        return self.width * self.height


class YunetDlibAgeDetector:
    """Real detector backed by bundled ONNX and dlib model files."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR

        yunet_path = self._verified_model_path(YUNET_MODEL_FILENAME)
        age_path = self._verified_model_path(AGE_MODEL_FILENAME)
        landmark_path = self._verified_model_path(LANDMARK_MODEL_FILENAME)

        self._yunet_path = yunet_path
        try:
            self._landmark_predictor = dlib.shape_predictor(str(landmark_path))
        except RuntimeError as exc:
            raise RuntimeError("Could not load the face landmark model.") from exc

        self._age_session, self._age_input, self._age_output = _load_age_session(age_path)

        # YuNet's Python wrapper keeps mutable input size and anchor state, so
        # each worker thread gets its own detector instance.
        self._local = threading.local()
        # dlib's stateful predictor and the age session share one small critical
        # section; both calls take only a few milliseconds.
        self._inference_lock = threading.Lock()

        # Fail fast at startup if YuNet cannot be loaded; the probe is discarded.
        _create_face_detector(yunet_path, 0.7)

    def _verified_model_path(self, filename: str) -> Path:
        path = self._model_dir / filename
        if not path.is_file():
            raise RuntimeError(f"Required model file is missing: {path}")
        digest = _sha256_file(path)
        if digest != _MODEL_SHA256[filename]:
            raise RuntimeError(f"Model checksum mismatch for {filename}.")
        return path

    def _face_detector(self, score_threshold: float) -> cv2.FaceDetectorYN:
        detectors: dict[float, cv2.FaceDetectorYN] | None = getattr(self._local, "detectors", None)
        if detectors is None:
            detectors = {}
            self._local.detectors = detectors
        detector = detectors.get(score_threshold)
        if detector is None:
            detector = _create_face_detector(self._yunet_path, score_threshold)
            detectors[score_threshold] = detector
        return detector

    def estimate_age(self, rgb: NDArray[np.uint8], settings: Settings) -> int:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must be an H x W x 3 uint8 array.")
        image = np.ascontiguousarray(rgb)
        height, width = image.shape[:2]
        if width < 16 or height < 16:
            raise AgeCheckError("no_face", "No face detected in the image.")

        detector = self._face_detector(settings.face_score_threshold)
        try:
            detector.setInputSize((width, height))
            _, raw_faces = detector.detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        except cv2.error as exc:
            raise RuntimeError("Face detection failed.") from exc

        selected = _select_face(raw_faces, width, height, settings)
        return self._estimate_face_age(image, selected)

    def _estimate_face_age(self, image: NDArray[np.uint8], face: _Face) -> int:
        with self._inference_lock:
            rectangle = dlib.rectangle(face.left, face.top, face.right - 1, face.bottom - 1)
            try:
                shape = self._landmark_predictor(image, rectangle)
                points = [(shape.part(i).x, shape.part(i).y) for i in range(shape.num_parts)]
                if shape.num_parts != _LANDMARK_COUNT or not _landmarks_plausible(
                    points, image.shape[1], image.shape[0]
                ):
                    raise AgeCheckError("invalid_face", _INVALID_FACE_MESSAGE)
                details = dlib.get_face_chip_details(shape, _AGE_INPUT_SIZE, _CHIP_PADDING)
                chip = dlib.extract_image_chip(image, details)
            except AgeCheckError:
                raise
            except (RuntimeError, ValueError):
                raise AgeCheckError("invalid_face", _INVALID_FACE_MESSAGE) from None

            if chip.dtype != np.uint8 or chip.shape != (_AGE_INPUT_SIZE, _AGE_INPUT_SIZE, 3):
                raise AgeCheckError("invalid_face", _INVALID_FACE_MESSAGE)
            return self._predict_age(chip)

    def _predict_age(self, chip: NDArray[np.uint8]) -> int:
        values = chip.astype(np.float32)
        values -= _AGE_RGB_MEANS
        values /= np.float32(256.0)
        tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None, ...])

        try:
            outputs = self._age_session.run([self._age_output], {self._age_input: tensor})
        except Exception as exc:
            raise RuntimeError("Age model inference failed.") from exc

        probabilities = np.asarray(outputs[0][0], dtype=np.float32)
        if (
            probabilities.shape != (_AGE_CLASSES,)
            or not np.isfinite(probabilities).all()
            or float(probabilities.min()) < -1e-4
            or float(probabilities.max()) > 1.0001
            or abs(float(probabilities.sum()) - 1.0) > 0.01
        ):
            raise AgeCheckError("invalid_face", _NO_ESTIMATE_MESSAGE)

        probabilities = np.clip(probabilities, 0.0, 1.0)
        # Sequential float32 accumulation matches dlib's original C++ age loop.
        estimate = np.multiply(_AGE_WEIGHTS[0], probabilities[0], dtype=np.float32)
        for index in range(1, _AGE_CLASSES):
            estimate += np.multiply(_AGE_WEIGHTS[index], probabilities[index], dtype=np.float32)

        age = math.floor(float(estimate) + 0.5)
        return max(0, min(_AGE_MAX_YEARS, age))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_face_detector(model_path: Path, score_threshold: float) -> cv2.FaceDetectorYN:
    try:
        return cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold,
            _YUNET_NMS_THRESHOLD,
            _YUNET_TOP_K,
        )
    except cv2.error as exc:
        raise RuntimeError("Could not load the face detection model.") from exc


def _load_age_session(path: Path) -> tuple[ort.InferenceSession, str, str]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    try:
        session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise RuntimeError("Could not load the age model.") from exc

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("Unexpected age model signature.")
    if list(inputs[0].shape[1:]) != [3, _AGE_INPUT_SIZE, _AGE_INPUT_SIZE]:
        raise RuntimeError("Unexpected age model input shape.")
    if len(outputs[0].shape) != 2 or outputs[0].shape[1] != _AGE_CLASSES:
        raise RuntimeError("Unexpected age model output shape.")
    return session, inputs[0].name, outputs[0].name


def _select_face(
    raw_faces: NDArray[np.float32] | None,
    width: int,
    height: int,
    settings: Settings,
) -> _Face:
    """Apply confidence and size rules, then return the face to estimate."""

    confident: list[_Face] = []
    if raw_faces is not None:
        for row in raw_faces:
            if len(row) < 15:
                continue
            score = float(row[14])
            if not math.isfinite(score) or score < settings.face_score_threshold:
                continue
            x, y, box_width, box_height = (float(value) for value in row[:4])
            if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
                continue
            if box_width <= 0 or box_height <= 0:
                continue
            left = max(0, math.floor(x))
            top = max(0, math.floor(y))
            right = min(width, math.ceil(x + box_width))
            bottom = min(height, math.ceil(y + box_height))
            if right <= left or bottom <= top:
                continue
            confident.append(_Face(left=left, top=top, right=right, bottom=bottom, score=score))

    if not confident:
        raise AgeCheckError("no_face", "No face detected in the image.")

    usable = [
        face
        for face in confident
        if face.width >= settings.min_face_size and face.height >= settings.min_face_size
    ]
    if not usable:
        raise AgeCheckError(
            "face_too_small",
            "The detected face is too small. The face must be at least "
            f"{settings.min_face_size} pixels wide and tall.",
        )

    if len(usable) > 1 and not settings.allow_multiple_faces:
        raise AgeCheckError(
            "multiple_faces",
            "Multiple faces detected. Send an image containing only one person.",
        )

    # Largest usable face wins; ties are broken by detector confidence.
    return max(usable, key=lambda face: (face.area, face.score))


def _landmarks_plausible(points: list[tuple[int, int]], width: int, height: int) -> bool:
    if len(points) != _LANDMARK_COUNT or len(set(points)) != _LANDMARK_COUNT:
        return False
    if not all(0 <= x < width and 0 <= y < height for x, y in points):
        return False
    # Points 0 and 2 are the outer eye corners in dlib's five-point layout.
    return math.dist(points[0], points[2]) >= 3.0
