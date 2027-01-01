"""Train the FameFinder classifier from images_aligned/ and save artifacts/famefinder_svm.joblib.

Pipeline: aligned 128x128 face crops -> pretrained FaceNet (InceptionResnetV1, VGGFace2)
512-D embeddings -> RBF SVM with Platt-scaled probabilities.

Reports a stratified 80/20 hold-out score and 5-fold cross-validation, then refits on all data.
Usage: python train.py [--data images_aligned]
"""
import argparse
import json
import os
import time

import cv2
import joblib
import numpy as np
import sklearn
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from facenet_pytorch import InceptionResnetV1

from famefinder.model import ARTIFACT_DIR, MODEL_PATH
from famefinder.preprocessing import to_facenet_tensor_array

SEED = 42


def load(data_dir):
    faces, labels = [], []
    for celeb in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, celeb)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            img = cv2.imread(os.path.join(d, f))
            if img is not None:
                faces.append(img)
                labels.append(celeb)
    return faces, labels


class TorchEmbedder:
    """FaceNet in PyTorch, used for training (serving uses the ONNX export of the same weights)."""

    def __init__(self):
        self.net = InceptionResnetV1(pretrained="vggface2").eval()

    @torch.no_grad()
    def __call__(self, faces_bgr):
        batch = torch.from_numpy(np.stack([to_facenet_tensor_array(f) for f in faces_bgr]))
        return self.net(batch).numpy()


def make_clf():
    return SVC(kernel="rbf", C=10, gamma=0.01, probability=True, random_state=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="images_aligned")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    faces, labels = load(args.data)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    print(f"Loaded {len(faces)} faces across {len(le.classes_)} classes")

    embedder = TorchEmbedder()
    t0 = time.time()
    X = np.concatenate([embedder(faces[i:i + 32]) for i in range(0, len(faces), 32)])
    print(f"Embedded in {time.time() - t0:.1f}s -> {X.shape}")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    holdout = make_clf().fit(Xtr, ytr)
    holdout_acc = holdout.score(Xte, yte)
    print(classification_report(yte, holdout.predict(Xte), target_names=le.classes_, digits=3))

    cv = cross_val_score(make_clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    metrics = {
        "n_images": len(faces),
        "n_classes": len(le.classes_),
        "holdout_accuracy": round(float(holdout_acc), 4),
        "holdout_test_size": int(len(yte)),
        "cv5_accuracy_mean": round(float(cv.mean()), 4),
        "cv5_accuracy_std": round(float(cv.std()), 4),
        "sklearn_version": sklearn.__version__,
    }
    print(json.dumps(metrics, indent=2))

    final = make_clf().fit(X, y)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    joblib.dump({"classifier": final, "classes": list(le.classes_), "metrics": metrics}, MODEL_PATH)
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
