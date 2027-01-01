"""API tests: python -m pytest tests/"""
import io
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "server"))

from app import app  # noqa: E402


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def upload(client, path, data=None, name="photo.jpg"):
    payload = data if data is not None else open(path, "rb").read()
    return client.post("/api/predict", data={"file": (io.BytesIO(payload), name)},
                       content_type="multipart/form-data")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and len(r.json["classes"]) == 10


@pytest.mark.parametrize("fname,expected", [("virat K.jpeg", "Virat Kohli"),
                                            ("Ms Dhoni.jpeg", "MS Dhoni")])
def test_known_faces(client, fname, expected):
    r = upload(client, os.path.join(ROOT, "test_images", fname))
    assert r.status_code == 200, r.json
    assert r.json["matches"][0]["name"] == expected
    assert len(r.json["matches"]) == 3


def test_missing_file(client):
    assert client.post("/api/predict").status_code == 400


def test_not_an_image(client):
    assert upload(client, None, data=b"not an image").status_code == 400


def test_no_face(client):
    blank = cv2.imencode(".jpg", np.full((200, 200, 3), 255, np.uint8))[1].tobytes()
    r = upload(client, None, data=blank)
    assert r.status_code == 422 and "No face" in r.json["error"]


def test_html_page(client):
    assert b"FameFinder" in client.get("/").data


def test_details(client):
    with open(os.path.join(ROOT, "test_images", "virat K.jpeg"), "rb") as f:
        r = client.post("/api/predict?details=1", data={"file": (f, "v.jpg")}, content_type="multipart/form-data")
    d = r.json
    assert r.status_code == 200
    assert len(d["embedding"]) == 512
    assert len(d["probabilities"]) == 10
    assert abs(sum(p["probability"] for p in d["probabilities"]) - 1) < 0.01
    assert set(d["timings_ms"]) == {"detect", "embed", "classify"}
    assert d["face_jpeg_base64"]
