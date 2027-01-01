"""FameFinder Flask service.

Routes
  GET  /              interactive demo page
  POST /api/predict   multipart field "file" -> verdict, match confidence + top-5 most similar people
                      ?details=1 also returns the aligned face crop, the 512-D embedding and timings
  GET  /api/people    the names in the gallery
  GET  /health        liveness + model metrics
"""
import base64
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
from flask import Flask, jsonify, render_template, request

from famefinder.model import FameFinder
from famefinder.preprocessing import decode_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

finder = FameFinder()
N_PEOPLE = len(finder.gallery.names)


def not_in_gallery_message():
    return f"Sorry, this face isn't in our list of {N_PEOPLE:,} celebrities."


@app.get("/health")
def health():
    return jsonify(status="ok", people=N_PEOPLE, rule=finder.gallery.rule, metrics=finder.gallery.metrics)


@app.get("/api/people")
def people():
    return jsonify(people=sorted(finder.gallery.names))


@app.post("/api/predict")
def api_predict():
    f = request.files.get("file")
    if f is None or f.filename == "":
        return jsonify(error="No file uploaded. Send an image in the 'file' field."), 400
    img = decode_image(f.read())
    if img is None:
        return jsonify(error="That file could not be read as an image."), 400
    r = finder.identify(img)
    if r is None:
        return jsonify(error="No face found. Try a clear, front-facing photo of one person."), 422
    top = r["matches"][0]
    body = {
        "in_gallery": bool(r["in_gallery"]),
        "name": top.name if r["in_gallery"] else None,
        "message": f"This looks like {top.name}." if r["in_gallery"] else not_in_gallery_message(),
        "matches": [{"name": m.name, "similarity": round(m.similarity, 4)} for m in r["matches"]],
        "confidence": round(r["confidence"], 4),
        "confidence_needed": finder.gallery.confidence_needed,
        "margin": round(r["margin"], 4),
        "faces_in_photo": r["n_faces"],
        "gallery_size": N_PEOPLE,
    }
    if request.args.get("details") in ("1", "true"):
        ok, buf = cv2.imencode(".jpg", r["face"])
        body.update(
            face_jpeg_base64=base64.b64encode(buf).decode() if ok else None,
            embedding=[round(float(v), 4) for v in r["embedding"]],
            timings_ms={k: round(v, 1) for k, v in r["timings_ms"].items()},
        )
    return jsonify(body)


@app.get("/")
def index():
    return render_template("index.html", n_people=N_PEOPLE, metrics=finder.gallery.metrics,
                           rule=finder.gallery.rule, people=sorted(finder.gallery.names))


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 8 MB)."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
