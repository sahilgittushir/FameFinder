# FameFinder

**Open-set celebrity face recognition you can see inside.** Upload a photo and FameFinder finds the face, turns it
into a 512-dimensional FaceNet embedding, and searches a gallery of **338 celebrities**. It names the person when the
match is strong enough, and it says so honestly when the face isn't one it knows, instead of forcing the nearest
celebrity onto a stranger.

### ▶ Live demo: **[famefinder.onrender.com](https://famefinder.onrender.com)**

> Hosted on Render's free tier. If nobody has visited in the last 15 minutes, the first request takes about a minute
> while the server wakes up.

![The FameFinder demo page](docs/demo-page.png)

## Results

Measured on data the model never saw: photos held out from each gallery person, and **75 whole celebrities held out
as strangers**.

| | |
|---|---|
| Right person in first place (closed set, 2,044 held-out photos) | **99.6%** (top 5: 100%) |
| Known people recognised at the threshold | **95.1%** |
| Known people matched to the **wrong** person | **0.2%** |
| Strangers correctly turned away ("not in our list") | **95.9%** (2,196 photos of 75 unseen people) |

The similarity threshold (0.73) was tuned on one half of the held-out photos and strangers; the numbers above come
from the other, untouched half.

| A known face | A face that isn't in the gallery |
|---|---|
| ![Embedding heatmap and the top matches for a known face](docs/model-output.png) | ![The "not in our list" verdict for a stranger](docs/not-in-list.png) |

## How it works

```
photo ─▶ YuNet face detection + 5 landmarks ─▶ rotate so the eyes are level, crop 160×160
      ─▶ FaceNet InceptionResnetV1 (VGGFace2 weights) ─▶ 512-D embedding        [ONNX Runtime]
      ─▶ cosine similarity against 10,204 reference faces ─▶ best score per person
      ─▶ above 0.73: that person  ·  below: "not in our list"
```

**Why a gallery instead of a classifier.** The first version of this project trained an SVM on 10 people. A
classifier has to be retrained whenever someone is added, and it always picks one of the people it knows. A gallery
of embeddings needs no retraining (adding a person means adding their embeddings), and a threshold gives an honest
"I don't know".

**Why FaceNet.** Training a face-recognition network from scratch needs millions of images. FaceNet, pretrained on
VGGFace2, already maps faces so that photos of the same person land close together; FameFinder reuses it (transfer
learning) and spends its effort on data quality, search and calibration.

## Building the gallery: download, clean, evaluate

1. **Pick the people** (`scripts/celebrities.txt`): a list of well-known adults from film, sport, music, politics,
   business and online media.
2. **Download** (`scripts/download_images.py`): about 40 photos per person from image search, run on my own machine.
   Photos stay local and are never committed or served; only embeddings ship.
3. **Clean automatically** (`scripts/build_gallery.py`), 14,215 photos in and 12,400 out:
   - YuNet keeps photos with one clear face, dropping 356 group photos, 91 with no face and 63 with a tiny face;
   - exact and near-duplicate photos removed (1,124, the same image re-posted or resized);
   - each person's dominant identity cluster is found from the embeddings, and photos of someone else are dropped (97);
   - photos that sit closer to another person's centroid than their own are dropped, and lookalike pairs are reported.
4. **Split honestly:** 75 people are held out entirely as strangers; for the other 338, about 20% of photos are held
   out as probes.
5. **Evaluate and pick the threshold:** closed-set top-1/top-5, then the threshold is tuned on one half of the probes
   and strangers and reported on the other half (`artifacts/gallery_metrics.json`).
6. **Export** `artifacts/gallery.npz`: names plus 10,204 float16 embeddings (about 10 MB), no photos.

## Serving

- **No PyTorch at runtime.** `export_onnx.py` exports FaceNet to ONNX and checks it against PyTorch (cosine
  similarity 1.0000). int8 quantization was tried (4× smaller) and rejected because it changed predictions.
- **Fits a free 512 MB instance.** ONNX Runtime runs with memory-lean settings. FaceNet takes about 28 ms per face on
  one CPU core, and searching 10,204 references takes a few milliseconds.
- **One preprocessing path.** The gallery build and the API import the same detection and alignment code
  (`famefinder/preprocessing.py`), so production faces are prepared exactly like gallery faces.
- Flask + gunicorn in a slim Docker image, running as a non-root user; GitHub Actions runs the tests and a Docker
  build on every push.

## API

```bash
curl -F file=@photo.jpg "https://famefinder.onrender.com/api/predict?details=1"
```

| Route | Returns |
|---|---|
| `POST /api/predict` | `in_gallery`, `name`, `message`, the 5 most similar people with cosine `similarity`, `threshold` |
| `POST /api/predict?details=1` | also the 512-value `embedding`, the aligned `face_jpeg_base64` and `timings_ms` (detect, embed, search) |
| `GET /api/people` | the names in the gallery |
| `GET /health` | status, gallery size, threshold and metrics |

Errors: `400` (missing or unreadable image), `413` (over 8 MB), `422` (no face found).

## Limitations

- **Who's in it.** The gallery is 338 people, mostly Indian film, sport and public figures plus Hollywood; the
  download was stopped partway through the full list.
- **Easier photos than real uploads.** Probes come from the same kind of web photos as the gallery, and cleaning keeps
  clear, single-face images. Real selfies (odd angles, low light) will be harder, and some known people will be turned
  away.
- **FaceNet has seen celebrities.** The VGGFace2 training set contains many public figures, which can make celebrity
  faces easier than truly unseen people.
- **The threshold is a trade-off.** A higher threshold means fewer false matches but more known people turned away.
  `artifacts/gallery_metrics.json` has the full threshold curve.

## Run it locally

```bash
pip install -r requirements.txt            # serving only
python -m pytest tests/                    # API tests (small fixture gallery)
python server/app.py                       # http://localhost:7860

# rebuild the gallery
pip install -r scripts/requirements-data.txt
python scripts/download_images.py          # photos -> data/raw/ (gitignored)
python scripts/build_gallery.py            # clean, split, evaluate -> artifacts/gallery.npz
```

## Project layout

```
famefinder/      detection and alignment (YuNet), FaceNet ONNX embedder, gallery search
server/          Flask app: demo page, JSON API, health check
scripts/         celebrity list, photo downloader, gallery build and evaluation
artifacts/       facenet.onnx, face_detection_yunet_2023mar.onnx, gallery.npz, gallery_metrics.json
model/           original exploration notebook (HOG+LBP baseline -> FaceNet + SVM) and a CLI predictor
tests/           pytest API tests with a small fixture gallery
docs/            README screenshots
```

## Author

Built by **Sahil Tushir** ([GitHub](https://github.com/sahilgittushir)). The gallery stores face embeddings of public
figures computed from web photos, for a non-commercial demo; no photos are stored or served.
