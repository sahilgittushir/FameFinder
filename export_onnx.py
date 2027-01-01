"""Export the pretrained FaceNet embedder to ONNX so serving needs no PyTorch.

Writes artifacts/facenet.onnx (fp32) and artifacts/facenet_int8.onnx (dynamic int8),
and checks both against PyTorch on the aligned dataset: max embedding error and
whether the trained SVM's predictions change.
Usage: python export_onnx.py [--data images_aligned]
"""
import argparse
import os

import joblib
import numpy as np
import onnxruntime as ort
import torch
from facenet_pytorch import InceptionResnetV1
from onnxruntime.quantization import QuantType, quantize_dynamic

from famefinder.model import ARTIFACT_DIR, MODEL_PATH
from famefinder.preprocessing import to_facenet_tensor_array
from train import load

FP32 = os.path.join(ARTIFACT_DIR, "facenet.onnx")
INT8 = os.path.join(ARTIFACT_DIR, "facenet_int8.onnx")  # evaluated, not shipped (gitignored)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="images_aligned")
    args = ap.parse_args()

    net = InceptionResnetV1(pretrained="vggface2").eval()
    dummy = torch.zeros(1, 3, 160, 160)
    torch.onnx.export(net, dummy, FP32, input_names=["input"], output_names=["embedding"],
                      dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17)
    quantize_dynamic(FP32, INT8, weight_type=QuantType.QUInt8)

    faces, _ = load(args.data)
    x = np.stack([to_facenet_tensor_array(f) for f in faces]).astype(np.float32)
    with torch.no_grad():
        ref = np.concatenate([net(torch.from_numpy(x[i:i + 32])).numpy() for i in range(0, len(x), 32)])
    clf = joblib.load(MODEL_PATH)["classifier"]
    ref_pred = clf.predict(ref)

    for path in (FP32, INT8):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out = np.concatenate([sess.run(None, {"input": x[i:i + 32]})[0] for i in range(0, len(x), 32)])
        cos = np.sum(out * ref, axis=1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1))
        agree = (clf.predict(out) == ref_pred).mean()
        print(f"{os.path.basename(path):20s} {os.path.getsize(path) / 1e6:6.1f} MB | "
              f"min cosine vs torch {cos.min():.5f} | SVM prediction agreement {agree:.2%}")


if __name__ == "__main__":
    main()
