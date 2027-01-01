"""Download the ArcFace MobileFaceNet used for recognition into artifacts/arcface_mbf.onnx.

    python scripts/fetch_arcface.py

The model comes from InsightFace's official `buffalo_s` release (w600k_mbf.onnx, trained on
WebFace600K). InsightFace publishes its pretrained models for non-commercial research use only,
so the file is downloaded from the official release and checked by SHA-256 rather than stored in
this repository. Standard library only, so the Docker build and CI can run it as is.
"""
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
MEMBER = "w600k_mbf.onnx"
SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "arcface_mbf.onnx")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    if os.path.exists(OUT) and sha256(open(OUT, "rb").read()) == SHA256:
        print(f"{OUT} already present")
        return
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=300) as r:
        archive = r.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        name = next(n for n in z.namelist() if n.endswith(MEMBER))
        data = z.read(name)
    if sha256(data) != SHA256:
        sys.exit(f"checksum mismatch for {MEMBER}: got {sha256(data)}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(data)
    print(f"wrote {OUT} ({len(data) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
