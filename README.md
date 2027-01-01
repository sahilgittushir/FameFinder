# FameFinder

Celebrity face recognition served as a REST API. Upload a photo and FameFinder returns the 3 most likely matches
out of 10 known people, with calibrated probabilities.

**Live demo:** https://famefinder.onrender.com (free instance: the first request after 15 idle minutes takes
about a minute to wake up)

![FameFinder UI](UI_Image/UI_FF.png)

## How it works

```
photo ─▶ Haar-cascade face detection + 30% margin crop (128×128)
      ─▶ FaceNet InceptionResnetV1 (VGGFace2 weights) ─▶ 512-D embedding      [ONNX Runtime]
      ─▶ RBF SVM with Platt scaling ─▶ top-3 names + probabilities            [scikit-learn]
```

1. **Data** (`data_collection.py`): about 100 images per person scraped with `icrawler`.
2. **Detection and cropping** (`face_align_and_crop.py`): an OpenCV Haar cascade keeps images with exactly one face
   and crops it with a 30% margin. This leaves 414 faces across 10 classes (`images_aligned/`).
3. **Embedding**: a pretrained FaceNet maps each face to 512-D, with FaceNet's fixed standardization `(x − 127.5) / 128`.
4. **Classifier** (`train.py`): an RBF SVM (`C=10, γ=0.01`), evaluated on a stratified hold-out split and with 5-fold CV.
5. **Export** (`export_onnx.py`): FaceNet is exported from PyTorch to ONNX and verified against PyTorch on every training
   image (cosine similarity 1.0000, 100% identical SVM predictions). int8 quantization was evaluated (4× smaller) and
   rejected because it changed 1.7% of predictions.
6. **Serving** (`server/app.py`): Flask + gunicorn with ONNX Runtime and no PyTorch at runtime. Training and serving share
   one preprocessing module (`famefinder/preprocessing.py`), so they can't drift apart.

## Results

| Approach | Accuracy |
|---|---|
| HOG + LBP features → RBF SVM (baseline, notebook) | 47.0% hold-out |
| FaceNet embeddings → RBF SVM | **91.6%** hold-out (83 images) · **89.9% ± 3.7%** 5-fold CV |

| Serving | |
|---|---|
| Inference (FaceNet + SVM), 1 CPU core | ~28 ms per image |
| Face detection | cascade runs on a copy scaled to ≤480 px, 3.5–5× faster than full resolution with the same predictions |
| Process memory (RSS) under load | ~380 MB, down from ~450 MB with ONNX Runtime memory tuning |
| Runtime dependencies | onnxruntime, scikit-learn, OpenCV, Flask (no PyTorch) |

**Limitations:** the model only knows 10 people and always picks among them, so the API flags low-confidence results
(top probability under 40%). The Haar cascade works best on clear, front-facing photos.

## API

```
GET  /health          status, classes, model metrics
POST /api/predict     multipart field "file" → {"matches":[{"name","probability"}], "low_confidence", "inference_ms"}
POST /api/predict?details=1   adds "probabilities" (all 10), "embedding" (512 floats),
                              "face_jpeg_base64" (the detected crop) and "timings_ms" {detect, embed, classify}
```

The demo page is a single server-rendered template with vanilla JavaScript. It calls `?details=1` and draws the real
face crop, the 512-D embedding as a 32×16 heatmap, and all class probabilities, so nothing on screen is simulated.

```bash
curl -F file=@photo.jpg "https://famefinder.onrender.com/api/predict?details=1"
```

Errors: `400` (missing or unreadable file), `413` (over 8 MB), `422` (no face found).

## Run locally

```bash
pip install -r requirements.txt            # serving only
python -m pytest tests/                    # API tests
python server/app.py                       # http://localhost:7860
docker build -t famefinder . && docker run -p 10000:10000 famefinder

pip install -r requirements-train.txt      # to retrain / re-export
python train.py && python export_onnx.py
```

## Deployment

- `Dockerfile`: slim Python 3.11 image, non-root user, gunicorn.
- `render.yaml`: Render Blueprint (free Docker web service, health check on `/health`, auto-deploy from `main`).
- `.github/workflows/ci.yml`: runs the tests and a Docker build on every push.

## Layout

```
famefinder/       preprocessing (detect, crop, standardize) + ONNX/SVM model wrapper
server/           Flask app (HTML upload page, JSON API, health check)
train.py          embeddings → SVM, hold-out + 5-fold CV → artifacts/
export_onnx.py    PyTorch → ONNX export + parity check
artifacts/        facenet.onnx, famefinder_svm.joblib, metrics.json
model/            exploration notebook (HOG+LBP baseline → FaceNet) + CLI predictor
tests/            pytest API tests
```

## Author

**Sahil Tushir**, [GitHub](https://github.com/sahilgittushir)
