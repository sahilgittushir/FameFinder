# FameFinder inference API: Flask + gunicorn + ONNX Runtime (no PyTorch at runtime).
# Serves YuNet (detection) + ArcFace MobileFaceNet (13.6 MB, recognition) and fits a 512 MB free instance.

# Stage 1: fetch the ArcFace model from InsightFace's official release (checked by SHA-256).
FROM python:3.11-slim AS model
WORKDIR /src
COPY scripts/fetch_arcface.py scripts/
RUN python scripts/fetch_arcface.py

# Stage 2: the service.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY famefinder ./famefinder
COPY server ./server
COPY artifacts/face_detection_yunet_2023mar.onnx artifacts/gallery.npz artifacts/people.json artifacts/compare.json ./artifacts/
COPY --from=model /src/artifacts/arcface_mbf.onnx ./artifacts/

USER app
ENV PYTHONUNBUFFERED=1 ORT_THREADS=1 PORT=10000
EXPOSE 10000
# Shell form so $PORT (set by Render) is expanded.
CMD gunicorn --chdir server --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 60 app:app
