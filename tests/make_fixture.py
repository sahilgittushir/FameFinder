"""Rebuild tests/fixtures/gallery_small.npz: 6 people from images/, same embedding and rule as the real gallery.

    python tests/make_fixture.py

MS Dhoni is left out on purpose so the tests can check the "not in our list" path.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from famefinder.model import ArcFaceEmbedder, FaceDetector, align_arcface  # noqa: E402

PEOPLE = ["elon_musk", "lionel_messi", "scarlett_johansson", "serena_williams", "tom_cruise", "virat_kohli"]
PER_PERSON = 40

if __name__ == "__main__":
    det, emb = FaceDetector(), ArcFaceEmbedder()
    names, refs, owner = [], [], []
    for p, slug in enumerate(PEOPLE):
        folder = os.path.join(ROOT, "images", slug)
        n = 0
        for f in sorted(os.listdir(folder)):
            img = cv2.imread(os.path.join(folder, f))
            faces = det.detect(img) if img is not None else []
            if not faces:
                continue
            refs.append(emb.embed_tta(align_arcface(img, faces[0])))
            owner.append(p)
            n += 1
            if n == PER_PERSON:
                break
        names.append(" ".join(w.capitalize() for w in slug.split("_")))
    real = np.load(os.path.join(ROOT, "artifacts", "gallery.npz"), allow_pickle=False)
    out = os.path.join(ROOT, "tests", "fixtures", "gallery_small.npz")
    np.savez_compressed(out, names=np.array(names), refs=np.array(refs, np.float16), owner=np.array(owner, np.int32),
                        rule=str(real["rule"]),
                        metrics=json.dumps({**json.loads(str(real["metrics"])), "people_in_gallery": len(names),
                                            "reference_photos": len(refs), "fixture": True}))
    print(f"wrote {out}: {len(names)} people, {len(refs)} references")
