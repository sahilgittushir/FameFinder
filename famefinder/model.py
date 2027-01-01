"""Serving-time model: YuNet detection -> FaceNet (ONNX) embedding -> gallery search.

The gallery holds L2-normalized FaceNet embeddings of reference photos for each known
person. A new face is scored against every person (best cosine similarity over that person's
references). If even the best score is below the threshold chosen on held-out data, the face
is reported as not in the gallery, instead of being forced onto the nearest celebrity.
"""
import json
import os
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .preprocessing import FaceDetector, align_crop, to_facenet_array

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
ONNX_PATH = os.path.join(ARTIFACT_DIR, "facenet.onnx")
GALLERY_PATH = os.environ.get("FAMEFINDER_GALLERY", os.path.join(ARTIFACT_DIR, "gallery.npz"))


@dataclass
class Match:
    name: str
    similarity: float


class Embedder:
    """FaceNet InceptionResnetV1 (VGGFace2 weights) exported to ONNX; returns L2-normalized 512-D vectors."""

    def __init__(self, path: str = ONNX_PATH, threads: Optional[int] = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("ORT_THREADS", "2"))
        # Memory-lean settings for small instances (~110 MB less RSS, same latency).
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def __call__(self, faces_bgr: List[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(faces_bgr), batch):
            x = np.stack([to_facenet_array(f) for f in faces_bgr[i:i + batch]]).astype(np.float32)
            out.append(self.sess.run(None, {"input": x})[0])
        e = np.concatenate(out)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


class Gallery:
    def __init__(self, path: str = GALLERY_PATH):
        z = np.load(path, allow_pickle=False)
        self.names = [str(n) for n in z["names"]]
        self.refs = z["refs"].astype(np.float32)        # (n_refs, 512), L2-normalized
        self.owner = z["owner"].astype(np.int64)        # (n_refs,) index into names
        self.threshold = float(z["threshold"])
        self.metrics = json.loads(str(z["metrics"]))

    def search(self, emb: np.ndarray, top_k: int = 5) -> List[Match]:
        sims = self.refs @ emb                           # cosine similarity to every reference
        best = np.full(len(self.names), -1.0, dtype=np.float32)
        np.maximum.at(best, self.owner, sims)            # best reference per person
        order = np.argsort(best)[::-1][:top_k]
        return [Match(self.names[i], float(best[i])) for i in order]


class FameFinder:
    def __init__(self, gallery_path: str = GALLERY_PATH, onnx_path: str = ONNX_PATH):
        self.detector = FaceDetector()
        self.embedder = Embedder(onnx_path)
        self.gallery = Gallery(gallery_path)

    @property
    def threshold(self) -> float:
        return self.gallery.threshold

    def identify(self, img_bgr: np.ndarray, top_k: int = 5) -> Optional[dict]:
        """None if no face; otherwise the crop, embedding, top-k matches, verdict and timings."""
        t0 = time.perf_counter()
        faces = self.detector.detect(img_bgr)
        if not faces:
            return None
        crop = align_crop(img_bgr, faces[0])
        t1 = time.perf_counter()
        emb = self.embedder([crop])[0]
        t2 = time.perf_counter()
        matches = self.gallery.search(emb, top_k)
        t3 = time.perf_counter()
        return {
            "face": crop,
            "n_faces": len(faces),
            "embedding": emb,
            "matches": matches,
            "in_gallery": matches[0].similarity >= self.threshold,
            "timings_ms": {"detect": (t1 - t0) * 1000, "embed": (t2 - t1) * 1000, "search": (t3 - t2) * 1000},
        }
