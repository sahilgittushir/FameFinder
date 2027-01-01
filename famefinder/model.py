"""Serving-time model: YuNet detection -> ArcFace (ONNX) embedding -> gallery search -> open-set decision.

The embedder is an ArcFace MobileFaceNet (InsightFace `buffalo_s`, trained on WebFace600K): 13.6 MB,
a 512-D embedding from a 112 x 112 landmark-aligned crop. It replaced FaceNet (InceptionResnetV1,
VGGFace2) after a head-to-head test on the same photos (see README); FaceNet is still used to
clean the photos during the gallery build, so the recognition model never grades its own labels.

The gallery holds L2-normalized embeddings of reference photos for each known person.
Every embedding (gallery and query) is the average of the face and its mirror image, which makes
it steadier on hard photos. A query is scored against every person as the mean of two cosine
similarities: to that person's closest reference photo and to the person's average face.

Whether the best-scoring person is accepted is decided by a small logistic model on two numbers:
the top score and its margin over the runner-up. Genuine matches tend to stand out from the rest
of the gallery even when the photo is hard (sunglasses, small face); strangers usually land close
to several people at once. The model and its cut-off are fitted on held-out people, and a face
that does not pass is reported as not in the gallery instead of being forced onto the nearest
celebrity.
"""
import json
import os
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .preprocessing import FaceDetector, align_arcface, to_arcface_array, to_facenet_array

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
FACENET_PATH = os.path.join(ARTIFACT_DIR, "facenet.onnx")       # build only (photo cleaning)
ARCFACE_PATH = os.path.join(ARTIFACT_DIR, "arcface_mbf.onnx")   # served; fetched by scripts/fetch_arcface.py
GALLERY_PATH = os.environ.get("FAMEFINDER_GALLERY", os.path.join(ARTIFACT_DIR, "gallery.npz"))


@dataclass
class Match:
    name: str
    similarity: float   # person score: mean of best-reference and average-face cosine similarity


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def person_scores(Q: np.ndarray, refs: np.ndarray, owner: np.ndarray, n: int) -> np.ndarray:
    """(n_queries, n_people) score = 0.5 * best reference similarity + 0.5 * average-face similarity."""
    Q = np.atleast_2d(Q)
    sims = Q @ refs.T
    best = np.full((len(Q), n), -1.0, dtype=np.float32)
    for i in range(len(Q)):
        np.maximum.at(best[i], owner, sims[i])
    cent = unit(np.stack([refs[owner == p].mean(0) for p in range(n)]))
    return 0.5 * best + 0.5 * (Q @ cent.T)


def decision_features(scores: np.ndarray) -> np.ndarray:
    """Top score and its margin over the runner-up, per query."""
    top2 = -np.sort(-np.atleast_2d(scores), axis=1)[:, :2]
    return np.c_[top2[:, 0], top2[:, 0] - top2[:, 1]]


def match_confidence(features: np.ndarray, rule: dict) -> np.ndarray:
    z = features @ np.array([rule["w_top"], rule["w_gap"]]) + rule["bias"]
    return 1.0 / (1.0 + np.exp(-z))


class OnnxEmbedder:
    """An ONNX face-embedding model; returns L2-normalized 512-D vectors."""

    def __init__(self, path: str, prep, threads: Optional[int] = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("ORT_THREADS", "2"))
        opts.log_severity_level = 3          # the ArcFace file declares batch 1; larger batches work but warn
        # Memory-lean settings for small instances (less RSS, same latency).
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.prep = prep

    def __call__(self, faces_bgr: List[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(faces_bgr), batch):
            x = np.stack([self.prep(f) for f in faces_bgr[i:i + batch]]).astype(np.float32)
            out.append(self.sess.run(None, {self.input: x})[0])
        return unit(np.concatenate(out))

    def embed_tta(self, face_bgr: np.ndarray) -> np.ndarray:
        """Average embedding of a face and its mirror image (one batch of 2), L2-normalized."""
        e = self([face_bgr, np.ascontiguousarray(face_bgr[:, ::-1])])
        return unit(e.mean(0))


def ArcFaceEmbedder(path: str = ARCFACE_PATH, threads: Optional[int] = None) -> OnnxEmbedder:
    return OnnxEmbedder(path, to_arcface_array, threads)


def FaceNetEmbedder(path: str = FACENET_PATH, threads: Optional[int] = None) -> OnnxEmbedder:
    return OnnxEmbedder(path, to_facenet_array, threads)


class Gallery:
    def __init__(self, path: str = GALLERY_PATH):
        z = np.load(path, allow_pickle=False)
        self.names = [str(n) for n in z["names"]]
        self.refs = z["refs"].astype(np.float32)        # (n_refs, 512), L2-normalized
        self.owner = z["owner"].astype(np.int64)        # (n_refs,) index into names
        self.rule = json.loads(str(z["rule"]))          # logistic weights + confidence cut-off
        self.metrics = json.loads(str(z["metrics"]))
        self.centroids = unit(np.stack([self.refs[self.owner == p].mean(0) for p in range(len(self.names))]))

    @property
    def confidence_needed(self) -> float:
        return float(self.rule["confidence_needed"])

    def scores(self, emb: np.ndarray) -> np.ndarray:
        best = np.full(len(self.names), -1.0, dtype=np.float32)
        np.maximum.at(best, self.owner, self.refs @ emb)   # closest reference per person
        return 0.5 * best + 0.5 * (self.centroids @ emb)   # ... averaged with the person's average face

    def search(self, emb: np.ndarray, top_k: int = 5):
        """Top-k matches plus the open-set verdict: (matches, confidence, margin, in_gallery)."""
        s = self.scores(emb)
        order = np.argsort(s)[::-1][:top_k]
        feats = decision_features(s[None])
        conf = float(match_confidence(feats, self.rule)[0])
        return ([Match(self.names[i], float(s[i])) for i in order], conf, float(feats[0, 1]),
                conf >= self.confidence_needed)


class FameFinder:
    def __init__(self, gallery_path: str = GALLERY_PATH, onnx_path: str = ARCFACE_PATH):
        self.detector = FaceDetector()
        self.embedder = ArcFaceEmbedder(onnx_path)
        self.gallery = Gallery(gallery_path)

    def identify(self, img_bgr: np.ndarray, top_k: int = 5) -> Optional[dict]:
        """None if no face; otherwise the crop, embedding, top-k matches, verdict and timings."""
        t0 = time.perf_counter()
        faces = self.detector.detect(img_bgr)
        if not faces:
            return None
        crop = align_arcface(img_bgr, faces[0])
        t1 = time.perf_counter()
        emb = self.embedder.embed_tta(crop)
        t2 = time.perf_counter()
        matches, conf, margin, in_gallery = self.gallery.search(emb, top_k)
        t3 = time.perf_counter()
        return {
            "face": crop,
            "n_faces": len(faces),
            "embedding": emb,
            "matches": matches,
            "confidence": conf,
            "margin": margin,
            "in_gallery": in_gallery,
            "timings_ms": {"detect": (t1 - t0) * 1000, "embed": (t2 - t1) * 1000, "search": (t3 - t2) * 1000},
        }
