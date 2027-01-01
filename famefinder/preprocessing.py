"""Face detection and alignment shared by the gallery builder and the API.

YuNet (OpenCV's CNN face detector) finds faces and 5 landmarks. The face is rotated so the
eyes are level, cropped as a square around the detection box with a margin, and resized to
FaceNet's 160 x 160 input. Both the gallery build and serving call these functions, so the
model always sees faces prepared the same way.
"""
import os
import threading
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

FACENET_SIZE = 160
MARGIN = float(os.environ.get("FACE_MARGIN", "0.2"))   # chosen on validation data (see scripts/README.md)
DETECT_MAX_SIDE = 640
MIN_SCORE = 0.8
YUNET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "artifacts", "face_detection_yunet_2023mar.onnx")


@dataclass
class Face:
    box: np.ndarray        # x, y, w, h in original-image pixels
    landmarks: np.ndarray  # 5 x 2: right eye, left eye, nose, right mouth, left mouth
    score: float

    @property
    def area(self) -> float:
        return float(self.box[2] * self.box[3])


class FaceDetector:
    def __init__(self, model_path: str = YUNET_PATH):
        self._det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), MIN_SCORE, 0.3, 50)
        self._lock = threading.Lock()  # the OpenCV detector object is not thread-safe

    def detect(self, img_bgr: np.ndarray) -> List[Face]:
        scale = min(1.0, DETECT_MAX_SIDE / max(img_bgr.shape[:2]))
        small = img_bgr if scale == 1.0 else cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self._lock:
            self._det.setInputSize((small.shape[1], small.shape[0]))
            _, raw = self._det.detect(small)
        if raw is None:
            return []
        faces = [Face(box=r[0:4] / scale, landmarks=r[4:14].reshape(5, 2) / scale, score=float(r[14])) for r in raw]
        return sorted(faces, key=lambda f: f.area, reverse=True)


def align_crop(img_bgr: np.ndarray, face: Face, margin: float = MARGIN, size: int = FACENET_SIZE) -> np.ndarray:
    """Rotate so the eyes are level, then crop a square around the face box (with margin)."""
    (rx, ry), (lx, ly) = face.landmarks[0], face.landmarks[1]
    angle = np.degrees(np.arctan2(ly - ry, lx - rx))
    x, y, w, h = face.box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + margin)
    # One affine warp: rotate about the face centre, then map the square onto size x size.
    m = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), size / side)
    m[0, 2] += size / 2 - cx
    m[1, 2] += size / 2 - cy
    return cv2.warpAffine(img_bgr, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def decode_image(data: bytes) -> Optional[np.ndarray]:
    """Decode uploaded bytes into a BGR image (None if not a valid image)."""
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def to_facenet_array(face_bgr: np.ndarray) -> np.ndarray:
    """160 x 160 BGR crop -> float32 CHW with FaceNet's fixed standardization ((x - 127.5) / 128)."""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (FACENET_SIZE, FACENET_SIZE):
        rgb = cv2.resize(rgb, (FACENET_SIZE, FACENET_SIZE))
    return ((rgb.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)
