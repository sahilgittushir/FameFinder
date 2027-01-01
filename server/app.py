"""FameFinder Flask service.

Routes
  GET  /              interactive demo page
  POST /api/predict   JSON API: multipart field "file" -> top-3 matches
                      ?details=1 also returns the face crop, the 512-D embedding,
                      all class probabilities and per-stage timings
  GET  /health        liveness + model metrics
"""
import base64
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
from flask import Flask, jsonify, render_template, request

from famefinder.model import LOW_CONFIDENCE, FameFinder, pretty
from famefinder.preprocessing import decode_image, detect_and_crop

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

finder = FameFinder()


class PredictionError(Exception):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.message, self.status = message, status


def run_prediction(file_storage):
    if file_storage is None or file_storage.filename == "":
        raise PredictionError("No file uploaded. Send an image in the 'file' field.", 400)
    t0 = time.perf_counter()
    img = decode_image(file_storage.read())
    if img is None:
        raise PredictionError("That file could not be read as an image.", 400)
    face = detect_and_crop(img)
    detect_ms = (time.perf_counter() - t0) * 1000
    if face is None:
        raise PredictionError("No face found. Try a clear, front-facing photo of one person.")
    result = finder.predict_detailed(face)
    result["detect_ms"] = detect_ms
    result["face"] = face
    return result


def as_matches(ms):
    return [{"name": m.name, "probability": round(m.probability, 4)} for m in ms]


@app.get("/health")
def health():
    return jsonify(status="ok", classes=finder.classes, metrics=finder.metrics)


@app.post("/api/predict")
def api_predict():
    try:
        r = run_prediction(request.files.get("file"))
    except PredictionError as e:
        return jsonify(error=e.message), e.status
    body = {
        "matches": as_matches(r["matches"]),
        "low_confidence": r["matches"][0].probability < LOW_CONFIDENCE,
        "inference_ms": round(r["embed_ms"] + r["classify_ms"], 1),
    }
    if request.args.get("details") in ("1", "true"):
        ok, buf = cv2.imencode(".jpg", r["face"])
        body.update(
            face_jpeg_base64=base64.b64encode(buf).decode() if ok else None,
            embedding=[round(float(v), 4) for v in r["embedding"]],
            probabilities=as_matches(r["all"]),
            timings_ms={k: round(r[k + "_ms"], 1) for k in ("detect", "embed", "classify")},
        )
    return jsonify(body)


@app.get("/")
def index():
    return render_template("index.html", classes=[pretty(c) for c in finder.classes], metrics=finder.metrics)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 8 MB)."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
