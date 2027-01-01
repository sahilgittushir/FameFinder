"""FameFinder Flask service.

Routes
  GET  /              interactive demo page
  POST /api/predict   multipart field "file" -> verdict, match confidence + top-5 most similar people
                      ?details=1 also returns the aligned face crop, the 512-D embedding and timings
                      ?sample=<id> runs one of the bundled sample photos instead of an upload
  POST /api/compare   multipart fields "a" and "b" -> are the two faces the same person?
  GET  /api/samples   the bundled sample photos (ids and names)
  GET  /api/people    everyone in the gallery: category, reference photos, closest lookalike
  GET  /health        liveness + model metrics
"""
import base64
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from famefinder.model import FameFinder
from famefinder.preprocessing import decode_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

finder = FameFinder()
N_PEOPLE = len(finder.gallery.names)
HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "artifacts")


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        return default


_details = {p["name"]: p for p in _load_json(os.path.join(ART, "people.json"), {"people": []})["people"]}
# Only people actually in the loaded gallery (the test fixture gallery is much smaller than people.json).
PEOPLE = [_details.get(str(n), {"name": str(n)}) for n in sorted(finder.gallery.names)]
_names = {p["name"] for p in PEOPLE}
PEOPLE = [{**p, "lookalike": p.get("lookalike") if p.get("lookalike") in _names else None} for p in PEOPLE]
COMPARE = _load_json(os.path.join(ART, "compare.json"), {"threshold": 0.255, "unsure_below": 0.175})
SAMPLES = _load_json(os.path.join(HERE, "samples", "samples.json"), [])
SAMPLE_IDS = {s["id"] for s in SAMPLES}


def not_in_gallery_message():
    return f"Sorry, this face isn't in our list of {N_PEOPLE:,} celebrities."


@app.get("/health")
def health():
    return jsonify(status="ok", people=N_PEOPLE, rule=finder.gallery.rule, metrics=finder.gallery.metrics)


@app.get("/api/people")
def people():
    return jsonify(people=PEOPLE)


@app.get("/api/samples")
def samples():
    return jsonify(samples=SAMPLES)


def read_upload(field):
    """(image, None) or (None, (error response, status))."""
    f = request.files.get(field)
    if f is None or f.filename == "":
        return None, (jsonify(error=f"No file uploaded. Send an image in the '{field}' field."), 400)
    img = decode_image(f.read())
    if img is None:
        return None, (jsonify(error="That file could not be read as an image."), 400)
    return img, None


def face_b64(face):
    ok, buf = cv2.imencode(".jpg", face)
    return base64.b64encode(buf).decode() if ok else None


@app.post("/api/predict")
def api_predict():
    sample = request.args.get("sample")
    if sample:
        if sample not in SAMPLE_IDS:
            return jsonify(error="Unknown sample."), 404
        with open(os.path.join(HERE, "samples", sample + ".jpg"), "rb") as fh:
            img = decode_image(fh.read())
    else:
        img, err = read_upload("file")
        if err:
            return err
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
        body.update(
            face_jpeg_base64=face_b64(r["face"]),
            embedding=[round(float(v), 4) for v in r["embedding"]],
            timings_ms={k: round(v, 1) for k, v in r["timings_ms"].items()},
        )
    return jsonify(body)


@app.post("/api/compare")
def api_compare():
    sides = {}
    for field in ("a", "b"):
        img, err = read_upload(field)
        if err:
            return err
        r = finder.identify(img)
        if r is None:
            return jsonify(error=f"No face found in photo {field.upper()}. Try a clear, front-facing photo."), 422
        sides[field] = r
    sim = float(np.dot(sides["a"]["embedding"], sides["b"]["embedding"]))
    if sim >= COMPARE["threshold"]:
        verdict, message = "same", "Same person."
    elif sim >= COMPARE["unsure_below"]:
        verdict, message = "unsure", "Too close to call."
    else:
        verdict, message = "different", "Two different people."

    def side(r):
        top = r["matches"][0]
        return {"face_jpeg_base64": face_b64(r["face"]), "faces_in_photo": r["n_faces"],
                "looks_like": top.name if r["in_gallery"] else None, "confidence": round(r["confidence"], 4)}

    return jsonify(similarity=round(sim, 4), verdict=verdict, message=message,
                   threshold=COMPARE["threshold"], unsure_below=COMPARE["unsure_below"],
                   a=side(sides["a"]), b=side(sides["b"]))


@app.get("/")
def index():
    return render_template("index.html", n_people=N_PEOPLE, metrics=finder.gallery.metrics,
                           rule=finder.gallery.rule, compare=COMPARE, samples=SAMPLES,
                           categories=sorted({p.get("category", "Other") for p in PEOPLE}))


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 8 MB)."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
