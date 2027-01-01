# FameFinder

**Face recognition you can see inside.** Upload a photo and FameFinder finds the face, turns it into a
512-dimensional FaceNet embedding, and asks a support vector machine which of 10 people it belongs to. The demo
page draws each of those steps from the live model: the crop it took, the embedding it produced, and the
probability it gave every person.

### ▶ Live demo: **[famefinder.onrender.com](https://famefinder.onrender.com)**

> Hosted on Render's free tier. If nobody has visited in the last 15 minutes, the first request takes about a
> minute while the server wakes up. After that, predictions come back in well under a second.

![The FameFinder demo page](docs/demo-page.png)

## What you see when you upload a photo

The page walks through the same three steps the server runs, using the real values from the API response.

![Embedding heatmap and class probabilities returned by the live model](docs/model-output.png)

1. **Find the face.** An OpenCV Haar cascade locates the largest face, adds a 30% margin and crops it to 128 × 128,
   exactly as the training images were prepared.
2. **Turn it into 512 numbers.** A pretrained FaceNet (InceptionResnetV1 with VGGFace2 weights) maps the face to a
   512-D embedding. The page shows it as a 32 × 16 heatmap, and you can hover any cell to read its value.
3. **Name the closest person.** An RBF SVM scores all 10 people, and Platt scaling turns those scores into
   probabilities. If the best score is under 40%, the page says the face is probably someone the model doesn't know.

Each step shows how long it took on the server.

## How it was built

**Data.** About 100 images per person were scraped with `icrawler` (`data_collection.py`). The Haar cascade kept
only images with exactly one face and cropped them (`face_align_and_crop.py`), which left 414 faces across 10 people.

**From handcrafted features to deep embeddings.** The first model used HOG and LBP features with an SVM and
reached 47% accuracy. Replacing those features with FaceNet embeddings, and keeping the same simple classifier,
lifted accuracy to about 90% (the exploration is in `model/famefinder_pipeline.ipynb`).

**Reproducible training.** `train.py` embeds every face, reports a stratified hold-out score and 5-fold
cross-validation, then refits on all the data and saves the classifier with its metrics in `artifacts/`.

**Serving without PyTorch.** `export_onnx.py` exports FaceNet to ONNX and checks it against PyTorch on every
training image. The embeddings match (cosine similarity 1.0000) and the SVM makes identical predictions. I also
tried int8 quantization, which made the model 4× smaller but changed 1.7% of predictions, so it didn't ship.
The server runs on ONNX Runtime with memory-lean settings, which keeps it at about 380 MB and lets it fit
Render's 512 MB free instance.

**One preprocessing path.** Training and serving import the same module (`famefinder/preprocessing.py`) for
detection, cropping and normalization, so what the model sees in production matches what it saw in training.
Detection runs on a copy of the photo scaled down to at most 480 px. That's 3.5–5× faster than full resolution
and gives the same predictions.

## Results

| Approach | Accuracy |
|---|---|
| HOG + LBP features → RBF SVM (baseline) | 47.0% hold-out |
| FaceNet embeddings → RBF SVM | **91.6%** hold-out on 83 faces, **89.9% ± 3.7%** 5-fold cross-validation |

| Serving | |
|---|---|
| FaceNet + SVM inference | about 28 ms per image on one CPU core; about 200 ms on Render's 0.1-CPU free instance |
| Memory | about 380 MB RSS under load, down from about 450 MB before tuning ONNX Runtime |
| Runtime dependencies | onnxruntime, scikit-learn, OpenCV, Flask, gunicorn (no PyTorch) |

**Limitations.** The model knows only these 10 people and always picks one of them, which is why low-confidence
results are flagged. The Haar cascade works best on clear, front-facing photos, and 414 training images is a
small dataset.

## API

The demo page uses the same public endpoint you can call yourself.

```bash
curl -F file=@photo.jpg "https://famefinder.onrender.com/api/predict?details=1"
```

| Route | Returns |
|---|---|
| `GET /health` | status, known classes, model metrics |
| `POST /api/predict` | `matches` (top 3 with probabilities), `low_confidence`, `inference_ms` |
| `POST /api/predict?details=1` | also `probabilities` for all 10 people, the 512-value `embedding`, `face_jpeg_base64` and `timings_ms` for detect, embed and classify |

Errors come back as `400` (missing or unreadable image), `413` (over 8 MB) or `422` (no face found).

## Run it locally

```bash
pip install -r requirements.txt        # serving dependencies only
python -m pytest tests/                # API tests
python server/app.py                   # open http://localhost:7860

# or with Docker
docker build -t famefinder . && docker run -p 10000:10000 famefinder
```

To retrain or re-export the model:

```bash
pip install -r requirements-train.txt
python train.py && python export_onnx.py
```

## Deployment

The app ships as a slim Python 3.11 Docker image that runs gunicorn as a non-root user. `render.yaml` describes
the free Render web service with a `/health` check, and GitHub Actions (`.github/workflows/ci.yml`) runs the tests
and a Docker build on every push.

## Project layout

```
famefinder/      preprocessing (detect, crop, normalize) and the ONNX + SVM model wrapper
server/          Flask app: demo page, JSON API, health check
train.py         embeddings → SVM, hold-out and 5-fold CV, saves artifacts/
export_onnx.py   PyTorch → ONNX export with a parity check
artifacts/       facenet.onnx, famefinder_svm.joblib, metrics.json
model/           exploration notebook (HOG + LBP baseline → FaceNet) and a CLI predictor
tests/           pytest API tests
docs/            README screenshots
```

## Author

Built by **Sahil Tushir**. [GitHub](https://github.com/sahilgittushir)

The training images are photos of public figures collected from the web and used only for this non-commercial
demo.
