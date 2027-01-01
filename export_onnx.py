"""Export the pretrained FaceNet embedder to ONNX so serving needs no PyTorch.

Writes artifacts/facenet.onnx and checks it against PyTorch on aligned face crops from the
given folder of photos (default: test_images/): cosine similarity of the embeddings must be ~1.
Also reports what dynamic int8 quantization would cost (evaluated, not shipped).
Usage: python export_onnx.py [--photos test_images]
"""
import argparse
import glob
import os

import cv2
import numpy as np
import onnxruntime as ort
import torch
from facenet_pytorch import InceptionResnetV1
from onnxruntime.quantization import QuantType, quantize_dynamic

from famefinder.model import ARTIFACT_DIR
from famefinder.preprocessing import FaceDetector, align_crop, to_facenet_array

FP32 = os.path.join(ARTIFACT_DIR, "facenet.onnx")
INT8 = os.path.join(ARTIFACT_DIR, "facenet_int8.onnx")  # gitignored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="test_images")
    args = ap.parse_args()

    net = InceptionResnetV1(pretrained="vggface2").eval()
    torch.onnx.export(net, torch.zeros(1, 3, 160, 160), FP32, input_names=["input"], output_names=["embedding"],
                      dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17)
    quantize_dynamic(FP32, INT8, weight_type=QuantType.QUInt8)

    det, crops = FaceDetector(), []
    for f in sorted(glob.glob(os.path.join(args.photos, "**", "*.*"), recursive=True)):
        img = cv2.imread(f)
        faces = det.detect(img) if img is not None else []
        if faces:
            crops.append(align_crop(img, faces[0]))
    x = np.stack([to_facenet_array(c) for c in crops]).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.from_numpy(x)).numpy()
    for path in (FP32, INT8):
        out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
        cos = (out * ref).sum(1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1))
        print(f"{os.path.basename(path):20s} {os.path.getsize(path) / 1e6:6.1f} MB | min cosine vs PyTorch "
              f"{cos.min():.5f} over {len(x)} faces")


if __name__ == "__main__":
    main()
