"""Command-line prediction: python model/predict_face.py path/to/photo.jpg"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2

from famefinder.model import FameFinder
from famefinder.preprocessing import detect_and_crop

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "test_images", "virat K.jpeg")
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    face = detect_and_crop(img)
    if face is None:
        sys.exit("No face found in the image.")
    for m in FameFinder().predict(face):
        print(f"{m.name}: {m.probability:.1%}")
