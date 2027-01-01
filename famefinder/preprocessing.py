"""Image preprocessing shared by training and serving, so both see identical inputs.

Training images in images_aligned/ were produced by face_align_and_crop.py
(Haar cascade, 30% margin, 128x128). Serving applies the same crop to uploads.
"""
from typing import Optional

import cv2
import numpy as np

CROP_SIZE = 128        # size used by face_align_and_crop.py
FACENET_SIZE = 160     # FaceNet input size
MARGIN = 0.3

_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def decode_image(data: bytes) -> Optional[np.ndarray]:
    """Decode uploaded bytes into a BGR image (None if not a valid image)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


DETECT_MAX_SIDE = 480  # run the cascade on a downscaled copy; crop from the full-resolution image


def detect_and_crop(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Crop the largest detected face with a margin, resized to CROP_SIZE. None if no face."""
    scale = min(1.0, DETECT_MAX_SIDE / max(img_bgr.shape[:2]))
    small = img_bgr if scale == 1.0 else cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = _cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = (int(round(v / scale)) for v in max(faces, key=lambda f: f[2] * f[3]))
    mx, my = int(w * MARGIN), int(h * MARGIN)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(img_bgr.shape[1], x + w + mx), min(img_bgr.shape[0], y + h + my)
    return cv2.resize(img_bgr[y1:y2, x1:x2], (CROP_SIZE, CROP_SIZE))


def to_facenet_tensor_array(face_bgr: np.ndarray) -> np.ndarray:
    """BGR face crop -> float32 CHW array with FaceNet's fixed standardization ((x-127.5)/128)."""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (FACENET_SIZE, FACENET_SIZE)).astype(np.float32)
    return ((rgb - 127.5) / 128.0).transpose(2, 0, 1)
