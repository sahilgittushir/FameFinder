"""Serving-time model: FaceNet (exported to ONNX, run with ONNX Runtime) + SVM classifier.

PyTorch is only needed for training and export (train.py, export_onnx.py); serving
depends on onnxruntime, which keeps the container small enough for a 512 MB free tier.
"""
import os
from dataclasses import dataclass
from typing import List

import joblib
import numpy as np

from .preprocessing import to_facenet_tensor_array

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "famefinder_svm.joblib")
ONNX_PATH = os.path.join(ARTIFACT_DIR, "facenet.onnx")

# Below this top-1 probability we tell the user the face may not be one of the known people.
LOW_CONFIDENCE = 0.40


@dataclass
class Match:
    name: str
    probability: float


class OnnxEmbedder:
    def __init__(self, path: str = ONNX_PATH):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        # Memory-lean settings for small instances (~110 MB less RSS, same latency).
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def __call__(self, faces_bgr: List[np.ndarray]) -> np.ndarray:
        batch = np.stack([to_facenet_tensor_array(f) for f in faces_bgr]).astype(np.float32)
        return self.sess.run(None, {"input": batch})[0]


class FameFinder:
    def __init__(self, model_path: str = MODEL_PATH, onnx_path: str = ONNX_PATH):
        bundle = joblib.load(model_path)
        self.clf = bundle["classifier"]
        self.classes = list(bundle["classes"])
        self.metrics = bundle.get("metrics", {})
        self.embedder = OnnxEmbedder(onnx_path)

    def predict(self, face_bgr: np.ndarray, top_k: int = 3) -> List[Match]:
        emb = self.embedder([face_bgr])
        probs = self.clf.predict_proba(emb)[0]
        order = np.argsort(probs)[::-1][:top_k]
        return [Match(pretty(self.classes[i]), float(probs[i])) for i in order]


def pretty(label: str) -> str:
    return " ".join(w.upper() if len(w) <= 2 else w.capitalize() for w in label.split("_"))
