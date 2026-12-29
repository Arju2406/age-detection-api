# Bundled models

These files are small, local, CPU-only models. They are loaded once at service
startup, verified against the SHA-256 hashes below, and never downloaded at
request time. The service makes no third-party API calls.

| File | Purpose | Size | SHA-256 | License / source |
| --- | --- | ---: | --- | --- |
| `face_detection_yunet_2026may.onnx` | YuNet face detector (OpenCV Zoo) | 229,738 bytes | `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0` | MIT. Source: [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). License text: [`licenses/YuNet-LICENSE.txt`](licenses/YuNet-LICENSE.txt). |
| `shape_predictor_5_face_landmarks.dat` | dlib five-point landmark predictor, used to align each face | 9,150,489 bytes | `c4b1e9804792707d3a405c2c16a80a20269e6675021f64a41d30fffafbc41888` | CC0 1.0 (public domain), Davis E. King / dlib-models. Source: [davisking/dlib-models](https://github.com/davisking/dlib-models). Notice: [`licenses/dlib-shape-predictor-notice.md`](licenses/dlib-shape-predictor-notice.md). |
| `age-v1.onnx` | dlib ResNet-10 age model (81 classes, ages 0-80), converted to ONNX | 10,768,819 bytes | `4f9f0075200bd8ea6cd65ae6e6893cf820c513169382c08e82e533158358ed1c` | CC0 1.0 (public domain), contributed by Cydral Technology to dlib-models. Source: [davisking/dlib-models](https://github.com/davisking/dlib-models); ONNX conversion from [mowshon/age-and-gender](https://github.com/mowshon/age-and-gender). Notice: [`licenses/Cydral-age-model-notice.md`](licenses/Cydral-age-model-notice.md). |

The hashes are pinned in `app/detection.py`; startup fails if a file is missing
or modified. The notices and license texts in `licenses/` are redistributed
with the model files as required by their upstream projects.

## Age model details

- Input: RGB face chip, `64 x 64`, NCHW float32. Normalization:
  `(pixel - [122.781998, 117.000999, 104.297997]) / 256.0`.
- Output: softmax probabilities for 81 age classes. Class 0 has weight `0.25`
  years; classes 1 through 80 have weights `1` through `80`.
- Estimate: weighted expected value accumulated in float32, then rounded half
  up to a whole year and clamped to `0..80`. This matches the original dlib
  C++ post-processing and the `age-and-gender` conversion.

YuNet is distributed under the MIT License. The dlib models are public domain
under CC0 1.0. Review the upstream model cards, licenses, and your own
regulatory obligations before production use; this document is not legal advice.
