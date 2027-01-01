"""Command-line prediction: python model/predict_face.py path/to/photo.jpg"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2

from famefinder.model import FameFinder

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python model/predict_face.py photo.jpg")
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Could not read image: {sys.argv[1]}")
    finder = FameFinder()
    r = finder.identify(img)
    if r is None:
        sys.exit("No face found in the image.")
    print("Match:" if r["in_gallery"] else "Not in the gallery. Closest:", r["matches"][0].name)
    for m in r["matches"]:
        print(f"  {m.name:30s} {m.similarity:.3f}")
    print(f"match confidence {r['confidence']:.1%} (needs {finder.gallery.confidence_needed:.0%}), "
          f"lead over runner-up {r['margin']:.3f}")
