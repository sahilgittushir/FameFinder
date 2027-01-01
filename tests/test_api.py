"""API tests against a small fixture gallery: python -m pytest tests/"""
import io
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ["FAMEFINDER_GALLERY"] = os.path.join(ROOT, "tests", "fixtures", "gallery_small.npz")
sys.path.insert(0, os.path.join(ROOT, "server"))

from app import app  # noqa: E402


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def post(client, data, query=""):
    return client.post("/api/predict" + query, data={"file": (io.BytesIO(data), "photo.jpg")},
                       content_type="multipart/form-data")


def photo(name):
    with open(os.path.join(ROOT, "test_images", name), "rb") as f:
        return f.read()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json["people"] == 6


def test_known_face_is_recognised(client):
    r = post(client, photo("virat K.jpeg"))
    assert r.status_code == 200, r.json
    assert r.json["in_gallery"] is True
    assert r.json["name"] == "Virat Kohli"
    assert len(r.json["matches"]) == 5
    assert r.json["confidence"] >= r.json["confidence_needed"]
    assert r.json["margin"] > 0


def test_face_not_in_gallery_is_rejected(client):
    r = post(client, photo("MSD.jpeg"))  # MS Dhoni is not in the fixture gallery
    assert r.status_code == 200
    assert r.json["in_gallery"] is False
    assert r.json["name"] is None
    assert "isn't in our list" in r.json["message"]
    assert r.json["confidence"] < r.json["confidence_needed"]


def test_details(client):
    d = post(client, photo("virat K.jpeg"), "?details=1").json
    assert len(d["embedding"]) == 512
    assert abs(np.linalg.norm(d["embedding"]) - 1) < 0.01
    assert set(d["timings_ms"]) == {"detect", "embed", "search"}
    assert d["face_jpeg_base64"]


def test_missing_file(client):
    assert client.post("/api/predict").status_code == 400


def test_not_an_image(client):
    assert post(client, b"not an image").status_code == 400


def test_no_face(client):
    blank = cv2.imencode(".jpg", np.full((200, 200, 3), 255, np.uint8))[1].tobytes()
    r = post(client, blank)
    assert r.status_code == 422 and "No face" in r.json["error"]


def test_people_and_page(client):
    assert len(client.get("/api/people").json["people"]) == 6
    assert b"Search 6 celebrities" in client.get("/").data
