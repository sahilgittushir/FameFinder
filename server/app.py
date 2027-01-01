"""FameFinder Flask service.

Routes
  GET  /              upload form (server-rendered, no JS framework)
  POST /              classify the uploaded image and render the result
  POST /api/predict   JSON API: multipart field "file" -> top-3 matches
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
    img = decode_image(file_storage.read())
    if img is None:
        raise PredictionError("That file could not be read as an image.", 400)
    face = detect_and_crop(img)
    if face is None:
        raise PredictionError("No face found. Try a clear, front-facing photo of one person.")
    t0 = time.perf_counter()
    matches = finder.predict(face)
    latency_ms = (time.perf_counter() - t0) * 1000
    return face, matches, latency_ms


@app.get("/health")
def health():
    return jsonify(status="ok", classes=finder.classes, metrics=finder.metrics)


@app.post("/api/predict")
def api_predict():
    try:
        _, matches, latency_ms = run_prediction(request.files.get("file"))
    except PredictionError as e:
        return jsonify(error=e.message), e.status
    return jsonify(
        matches=[{"name": m.name, "probability": round(m.probability, 4)} for m in matches],
        low_confidence=matches[0].probability < LOW_CONFIDENCE,
        inference_ms=round(latency_ms, 1),
    )


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"classes": [pretty(c) for c in finder.classes], "metrics": finder.metrics}
    if request.method == "POST":
        try:
            face, matches, latency_ms = run_prediction(request.files.get("file"))
            ok, buf = cv2.imencode(".jpg", face)
            ctx.update(
                matches=matches,
                low_confidence=matches[0].probability < LOW_CONFIDENCE,
                latency_ms=latency_ms,
                face_b64=base64.b64encode(buf).decode() if ok else None,
            )
        except PredictionError as e:
            ctx["error"] = e.message
    return render_template("index.html", **ctx)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 8 MB)."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
