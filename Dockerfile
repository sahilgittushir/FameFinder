# FameFinder inference API: Flask + gunicorn + ONNX Runtime (no PyTorch at runtime).
# Image stays small and the process uses ~380 MB RSS, so it fits a 512 MB free instance.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY famefinder ./famefinder
COPY server ./server
COPY artifacts/facenet.onnx artifacts/face_detection_yunet_2023mar.onnx artifacts/gallery.npz ./artifacts/

USER app
ENV PYTHONUNBUFFERED=1 ORT_THREADS=1 PORT=10000
EXPOSE 10000
# Shell form so $PORT (set by Render) is expanded.
CMD gunicorn --chdir server --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 60 app:app
