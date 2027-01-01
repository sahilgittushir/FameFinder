# FameFinder

**Open-set celebrity face recognition you can see inside.** Upload a photo and FameFinder finds the face, turns it
into a 512-dimensional ArcFace embedding, and searches a gallery of **338 celebrities**. It names the person when the
match is strong enough, and it says so honestly when the face isn't one it knows, instead of forcing the nearest
celebrity onto a stranger.

### ▶ Live demo: **[famefinder.onrender.com](https://famefinder.onrender.com)**

> Hosted on Render's free tier. If nobody has visited in the last 15 minutes, the first request takes about a minute
> while the server wakes up.

![The FameFinder demo page](docs/demo-page.png)

**What you can do on the page**

- **Identify:** drop, paste or upload a photo and watch the three steps: the aligned face, its 512-number embedding
  as a heatmap, and the search with a match-confidence bar.
- **Webcam:** snap a frame from your camera and identify it (frames stay in the browser until you press Snap).
- **Compare two faces:** works for anyone, not just the gallery. The "same person" cut-off (0.25 cosine similarity)
  was calibrated on photo pairs of people held out from the fit: it accepts 97.8% of same-person pairs and wrongly
  accepts 0.1% of different-person pairs.
- **Try a celebrity:** one-tap sample photos, three people in the gallery and four who aren't.
- **Browse the 338:** search and filter everyone in the gallery, with each person's closest lookalike.

| Compare two faces | Browse the gallery |
|---|---|
| ![Two photos of the same person scored 0.67](docs/compare.png) | ![The searchable gallery of 338 people](docs/browse.png) |

## Results

Measured on data the model never saw: photos held out from each gallery person, and **75 whole celebrities held out
as strangers**.

| | |
|---|---|
| Right person in first place (closed set, 2,044 held-out photos) | **99.95%** |
| Known people recognised | **99.5%** |
| Known people matched to the **wrong** person | **0%** |
| Strangers correctly turned away ("not in our list") | **99.9%** (2,196 photos of 75 unseen people) |
| Same, averaged over 8 random gallery/stranger splits | 99.4% ± 0.2 recognised, 99.8% ± 0.3 turned away |
| Faces shrunk to 28 px (small, blurry faces) | 93% recognised, 99.9% of strangers still turned away |

The decision rule and its cut-off were fitted on one half of the held-out photos and strangers; the numbers above come
from the other, untouched half.

On a second, separate photo set (`images/`, about 60–80 photos each of 10 people, 3 in the gallery and 7 not), every
photo of the 7 strangers was turned away, and 94–99% of photos of the 3 known people were recognised. The misses are
side profiles, a cartoon and a full-body shot with a tiny face; the two "wrong" answers turned out to be mislabelled
photos (a photo filed as MS Dhoni that is Disha Patani, and one filed as Virat Kohli that is MS Dhoni).

| A known face | A face that isn't in the gallery |
|---|---|
| ![Embedding heatmap and the top matches for a known face](docs/model-output.png) | ![The "not in our list" verdict for a stranger](docs/not-in-list.png) |

## How it works

```
photo ─▶ YuNet face detection + 5 landmarks ─▶ similarity transform onto the ArcFace template, 112×112
      ─▶ ArcFace MobileFaceNet on the face and its mirror image, averaged ─▶ 512-D embedding   [ONNX Runtime]
      ─▶ score per person = ½ · similarity to their closest photo + ½ · similarity to their average face
      ─▶ logistic model on (top score, margin over the runner-up) ─▶ match confidence
      ─▶ at least 21%: that person  ·  below: "not in our list"
```

**Why a gallery instead of a classifier.** The first version of this project trained an SVM on 10 people. A
classifier has to be retrained whenever someone is added, and it always picks one of the people it knows. A gallery
of embeddings needs no retraining (adding a person means adding their embeddings), and a calibrated cut-off gives an
honest "I don't know".

**Why a pretrained embedder.** Training a face-recognition network from scratch needs millions of images. A network
trained with a metric-learning loss already maps faces so that photos of the same person land close together;
FameFinder reuses one (transfer learning) and spends its effort on data quality, search and calibration.

**Why the margin matters.** A single similarity threshold turned away real matches on hard photos (sunglasses, a small
face in a full-body shot) that scored just under the line. Those photos still stand far ahead of everyone else in the
gallery, while strangers usually land close to several people at once. So the decision looks at both the top score
and its lead over the runner-up.

## Experiments: how it got from 95% to 99.5%

Every row uses the same cleaned photos, the same 8 random gallery/stranger splits and the same protocol (rule fitted
on the validation half, reported on the test half). Mean ± standard deviation over the 8 splits.

| Change | Top-1 % | Known recognised % | Wrong person % | Strangers turned away % | Recognised at 28 px % |
|---|---|---|---|---|---|
| FaceNet, closest photo, single threshold (first version) | 99.56 | 94.0 ± 0.8 | 0.05 | 97.9 ± 0.6 | 76.9 |
| + decision on score *and* margin over the runner-up | 99.56 | 94.7 ± 0.5 | 0.00 | 98.5 ± 0.8 | 79.5 |
| + score also uses the person's average face | 99.80 | 95.8 ± 0.7 | 0.00 | 98.8 ± 0.6 | 82.5 |
| + mirror-image averaging | 99.77 | 96.0 ± 0.8 | 0.00 | 98.8 ± 0.7 | 82.0 |
| ArcFace MobileFaceNet instead, closest photo, single threshold | 99.80 | 98.8 ± 0.1 | 0.00 | 99.7 ± 0.3 | 88.0 |
| **ArcFace with all of the above (shipped)** | **99.85** | **99.3 ± 0.3** | **0.00** | **99.8 ± 0.2** | **91.8** |

Also tried: averaging a person's top 2 or top 3 photos instead of the closest one (about the same as the average-face
blend), and a third decision feature (how far the top score stands out from the rest of the gallery, in standard
deviations), which recognised slightly more known people but turned away fewer strangers.

**Why ArcFace won.** FaceNet (InceptionResnetV1, VGGFace2 weights, 94 MB) was the first model. ArcFace MobileFaceNet
(InsightFace `buffalo_s`, trained on WebFace600K with an additive angular margin loss) is 7× smaller (13.6 MB), faster,
and separates identities much more cleanly: most of the gain is on hard photos, where it recognises 88% of 28 px
faces against FaceNet's 77%. A larger ArcFace (ResNet-50, 174 MB) measured about 20× slower per face on the same CPU, too much for a
0.1-CPU free instance when MobileFaceNet already leaves under 1% of errors, so it wasn't shipped.

**FaceNet still cleans the data.** The photo cleaning runs on FaceNet embeddings, so the model that is evaluated and
served never decided which of its own training labels to trust.

## Building the gallery: download, clean, evaluate

1. **Pick the people** (`scripts/celebrities.txt`): a list of well-known adults from film, sport, music, politics,
   business and online media.
2. **Download** (`scripts/download_images.py`): about 40 photos per person from image search, run on my own machine.
   The downloaded photos stay local and are never committed; only embeddings ship (the demo's seven sample photos
   come from the repo's own `images/` test set).
3. **Clean automatically** (`scripts/build_gallery.py`), 14,215 photos in and 12,400 out:
   - YuNet keeps photos with one clear face, dropping 356 group photos, 91 with no face and 63 with a tiny face;
   - exact and near-duplicate photos removed (1,124, the same image re-posted or resized);
   - each person's dominant identity cluster is found from the embeddings, and photos of someone else are dropped (97);
   - photos that sit closer to another person's centroid than their own are dropped, and lookalike pairs are reported.
4. **Split honestly:** 75 people are held out entirely as strangers; for the other 338, about 20% of photos are held
   out as probes.
5. **Evaluate and fit the decision rule:** closed-set top-1/top-5, then the logistic rule and its cut-off are fitted on
   one half of the probes and strangers and reported on the other half, repeated over 8 random splits, plus a
   low-resolution stress test (`artifacts/gallery_metrics.json`).
6. **Export** `artifacts/gallery.npz`: names, 10,204 float16 ArcFace embeddings (about 10 MB) and the rule, no photos.

## Serving

- **No PyTorch at runtime.** The server runs YuNet and ArcFace through ONNX Runtime. ArcFace is downloaded from
  InsightFace's official release and checked by SHA-256 (`scripts/fetch_arcface.py`, run by the Docker build and CI).
  FaceNet, used only for cleaning, was exported with `export_onnx.py` and checked against PyTorch (cosine similarity
  1.0000).
- **Fits a free 512 MB instance with room to spare.** About 190 MB of memory in total (down from about 380 MB with
  FaceNet). Both embeddings (face and mirror image) take about 20–30 ms on one CPU core, and the search a few
  milliseconds.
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
| `POST /api/predict` | `in_gallery`, `name`, `message`, the 5 most similar people with their `similarity` score, `confidence`, `confidence_needed`, `margin` |
| `POST /api/predict?details=1` | also the 512-value `embedding`, the aligned `face_jpeg_base64` and `timings_ms` (detect, embed, search) |
| `POST /api/predict?sample=<id>` | the same, for one of the bundled sample photos |
| `POST /api/compare` (fields `a`, `b`) | `similarity`, `verdict` (`same`, `unsure`, `different`), both aligned faces and who each looks like |
| `GET /api/samples` | the bundled sample photos |
| `GET /api/people` | everyone in the gallery: category, reference photos, closest lookalike |
| `GET /health` | status, gallery size, decision rule and metrics |

Errors: `400` (missing or unreadable image), `413` (over 8 MB), `422` (no face found).

## Limitations

- **Who's in it.** The gallery is 338 people, mostly Indian film, sport and public figures plus Hollywood; the
  download was stopped partway through the full list.
- **Easier photos than real uploads.** Probes come from the same kind of web photos as the gallery, and cleaning keeps
  clear, single-face images. Real selfies (odd angles, low light) will be harder, and some known people will be turned
  away.
- **The model has probably seen celebrities.** WebFace600K (like FaceNet's VGGFace2) was collected from celebrity
  photos on the web, so some of these people, including some held-out strangers, may be in its training data. That can
  make these faces easier than truly unseen people.
- **Side profiles and cartoons.** The gallery is mostly frontal photos; strong profiles are usually turned away rather
  than matched.
- **The cut-off is a trade-off.** A higher cut-off means fewer false matches but more known people turned away.
  `artifacts/gallery_metrics.json` has the full curve.
- **Model licence.** InsightFace's pretrained models are for non-commercial research use; this is a non-commercial
  demo, and the model file is downloaded from the official release, not redistributed here.

## Run it locally

```bash
pip install -r requirements.txt            # serving only
python scripts/fetch_arcface.py            # ArcFace model -> artifacts/arcface_mbf.onnx
python -m pytest tests/                    # API tests (small fixture gallery)
python server/app.py                       # http://localhost:7860

# rebuild the gallery
pip install -r scripts/requirements-data.txt -r requirements-build.txt
python scripts/download_images.py          # photos -> data/raw/ (gitignored)
python scripts/build_gallery.py            # clean, split, fit rule, evaluate -> artifacts/gallery.npz
```

## Project layout

```
famefinder/      detection and alignment (YuNet), ArcFace/FaceNet ONNX embedders, gallery search and decision rule
server/          Flask app: demo page, JSON API, health check, sample photos
scripts/         celebrity list, photo downloader, ArcFace download, gallery build and evaluation,
                 make_ui_data.py (people.json, compare.json)
artifacts/       face_detection_yunet_2023mar.onnx, facenet.onnx (cleaning), gallery.npz, gallery_metrics.json
model/           original exploration notebook (HOG+LBP baseline -> FaceNet + SVM) and a CLI predictor
tests/           pytest API tests with a small fixture gallery (tests/make_fixture.py rebuilds it)
docs/            README screenshots
```

## Author

Built by **Sahil Tushir** ([GitHub](https://github.com/sahilgittushir)). The gallery stores face embeddings of public
figures computed from web photos, for a non-commercial demo. Uploaded photos are processed in memory and never stored.
