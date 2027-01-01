"""Clean the downloaded photos, build the face gallery, pick the "not in the list" threshold
and evaluate everything on held-out data.

    python scripts/build_gallery.py [--raw data/raw] [--known 1000]

Stages
  1. Embed     every photo: YuNet detection, keep photos with one clear face, align, FaceNet.
               Cached in data/embeddings.npz so later stages re-run in seconds.
  2. Clean     each person: drop exact and near-duplicate photos, find the person's dominant
               identity cluster (web results contain other people), drop outliers, then drop photos
               that look more like someone else in the list than like the labelled person.
  3. Split     people into a gallery of `--known` people and held-out "strangers"; split each
               known person's photos into gallery references and probe photos.
  4. Evaluate  closed-set top-1/top-5, then choose the similarity threshold on a validation half
               and report open-set results (known people recognised, strangers rejected) on the
               untouched test half.
  5. Export    artifacts/gallery.npz (embeddings and names only, no photos) + metrics.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from famefinder.model import ARTIFACT_DIR, Embedder  # noqa: E402
from famefinder.preprocessing import FaceDetector, align_crop  # noqa: E402

DATA = os.path.join(ROOT, "data")
SEED = 42

# Cleaning thresholds (cosine similarity between L2-normalized FaceNet embeddings)
MIN_IMAGE_SIDE = 100
MIN_FACE_SIDE = 56
SECOND_FACE_RATIO = 0.35   # a second face bigger than this fraction of the first = group photo, skip
NEAR_DUPLICATE = 0.97      # same photo re-encoded or resized
SEED_NEIGHBOUR = 0.55      # neighbours used to find the densest (dominant identity) point
CLUSTER_KEEP = 0.50        # keep photos at least this similar to the identity centroid
MIN_PHOTOS = 10            # people with fewer clean photos are dropped
MAX_PHOTOS = 40


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 1. embed
def person_name(folder, slug):
    p = os.path.join(folder, "_name.txt")
    if os.path.exists(p):
        return open(p, encoding="utf-8").read().strip()
    return " ".join(w.upper() if len(w) <= 2 else w.capitalize() for w in slug.split("_"))


_local = threading.local()


def detect_one(path):
    """Return (aligned 160x160 crop, md5) or (None, reason)."""
    if not hasattr(_local, "det"):
        _local.det = FaceDetector()
    try:
        data = open(path, "rb").read()
    except OSError:
        return None, "unreadable"
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, "not an image"
    if min(img.shape[:2]) < MIN_IMAGE_SIDE:
        return None, "too small"
    faces = _local.det.detect(img)
    if not faces:
        return None, "no face"
    f0 = faces[0]
    if len(faces) > 1 and faces[1].area > SECOND_FACE_RATIO * f0.area:
        return None, "several faces"
    if min(f0.box[2], f0.box[3]) < MIN_FACE_SIDE:
        return None, "face too small"
    return align_crop(img, f0), hashlib.md5(data).hexdigest()


def embed_all(raw_dir, cache):
    people = sorted(d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d)))
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        done = set(str(s) for s in z["slug"])
        E, slugs, paths, md5s = [z["emb"]], list(z["slug"]), list(z["path"]), list(z["md5"])
        rejects = json.loads(str(z["rejects"]))
    else:
        done, E, slugs, paths, md5s, rejects = set(), [], [], [], [], {}
    todo = [p for p in people if p not in done]
    log(f"embedding: {len(people)} people in {raw_dir}, {len(todo)} not cached yet")
    embedder = Embedder(threads=4)
    pool = ThreadPoolExecutor(4)
    t0 = time.time()
    for i, slug in enumerate(todo, 1):
        folder = os.path.join(raw_dir, slug)
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        crops, kept = [], []
        rej = {}
        for f, (crop, info) in zip(files, pool.map(detect_one, files)):
            if crop is None:
                rej[info] = rej.get(info, 0) + 1
            else:
                crops.append(crop)
                kept.append((f, info))
        rejects[slug] = {"downloaded": len(files), **rej}
        if crops:
            E.append(embedder(crops))
            for f, h in kept:
                slugs.append(slug)
                paths.append(os.path.relpath(f, raw_dir))
                md5s.append(h)
        else:
            E.append(np.zeros((0, 512), np.float32))
        if i % 25 == 0 or i == len(todo):
            rate = (time.time() - t0) / i
            log(f"  {i}/{len(todo)} people embedded, ~{rate * (len(todo) - i) / 60:.0f} min left")
            np.savez(cache, emb=np.concatenate(E).astype(np.float32), slug=np.array(slugs), path=np.array(paths),
                     md5=np.array(md5s), rejects=json.dumps(rejects))
    emb = np.concatenate(E).astype(np.float32) if E else np.zeros((0, 512), np.float32)
    np.savez(cache, emb=emb, slug=np.array(slugs), path=np.array(paths), md5=np.array(md5s), rejects=json.dumps(rejects))
    return emb, np.array(slugs), np.array(paths), np.array(md5s), rejects


# ---------------------------------------------------------------- 2. clean
def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def clean_person(E, md5):
    """Indices of photos to keep for one person, plus a per-stage count."""
    idx, seen = [], set()
    for i, h in enumerate(md5):                       # exact duplicates
        if h not in seen:
            seen.add(h)
            idx.append(i)
    stats = {"unique": len(idx)}
    kept = []
    for i in idx:                                      # near duplicates
        if not kept or float(np.max(E[kept] @ E[i])) < NEAR_DUPLICATE:
            kept.append(i)
    stats["not_near_duplicate"] = len(kept)
    if len(kept) < MIN_PHOTOS:
        return [], stats
    X = E[kept]
    S = X @ X.T
    seed = int(np.argmax((S > SEED_NEIGHBOUR).sum(1)))  # densest point = the labelled person (usually)
    c = unit(X[S[seed] > SEED_NEIGHBOUR].mean(0))
    for _ in range(3):
        keep = X @ c >= CLUSTER_KEEP
        c = unit(X[keep].mean(0))
    final = [kept[j] for j in np.where(X @ c >= CLUSTER_KEEP)[0]]
    stats["same_identity"] = len(final)
    return final, stats


# ---------------------------------------------------------------- 3-4. split + evaluate
def best_per_person(Q, refs, owner, n):
    """(n_queries, n_people) best cosine similarity over each person's references."""
    sims = Q @ refs.T
    out = np.full((len(Q), n), -1.0, dtype=np.float32)
    for p in range(n):
        cols = owner == p
        if cols.any():
            out[:, p] = sims[:, cols].max(1)
    return out


def open_set(scores_known, labels_known, scores_unknown, t):
    top = scores_known.argmax(1)
    best = scores_known.max(1)
    accepted = best >= t
    correct = accepted & (top == labels_known)
    wrong = accepted & (top != labels_known)
    rejected_unknown = scores_unknown.max(1) < t
    return {
        "known_correct": float(correct.mean()),
        "known_wrong_person": float(wrong.mean()),
        "known_rejected": float((~accepted).mean()),
        "strangers_rejected": float(rejected_unknown.mean()),
        "strangers_accepted": float((~rejected_unknown).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(DATA, "raw"))
    ap.add_argument("--known", type=int, default=1000)
    ap.add_argument("--min-strangers", type=int, default=100)
    ap.add_argument("--out", default=ARTIFACT_DIR)
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)

    emb, slugs, paths, md5s, rejects = embed_all(args.raw, os.path.join(DATA, "embeddings.npz"))
    names = {s: person_name(os.path.join(args.raw, s), s) for s in sorted(set(rejects))}

    # --- clean each person
    people, report = {}, []
    for s in sorted(rejects):
        rows = np.where(slugs == s)[0]
        keep, stats = clean_person(emb[rows], md5s[rows]) if len(rows) else ([], {})
        people[s] = rows[keep]
        report.append({"slug": s, "name": names[s], **rejects[s], "with_one_clear_face": len(rows), **stats})
    # cross-identity check: drop photos closer to another person's centroid than to their own
    alive = [s for s in people if len(people[s]) >= MIN_PHOTOS]
    C = unit(np.stack([emb[people[s]].mean(0) for s in alive]))
    lookalikes = []
    for a, s in enumerate(alive):
        X = emb[people[s]]
        sims = X @ C.T
        own = sims[:, a].copy()
        sims[:, a] = -1
        people[s] = people[s][own > sims.max(1)]
    CC = C @ C.T
    np.fill_diagonal(CC, -1)
    for a, b in zip(*np.where(np.triu(CC) > 0.75)):
        lookalikes.append((names[alive[a]], names[alive[b]], round(float(CC[a, b]), 3)))
    rng = random.Random(SEED)
    for s in people:
        if len(people[s]) > MAX_PHOTOS:
            people[s] = np.array(sorted(rng.sample(list(people[s]), MAX_PHOTOS)))
    for r in report:
        r["final"] = len(people[r["slug"]]) if len(people[r["slug"]]) >= MIN_PHOTOS else 0
    survivors = sorted(s for s in people if len(people[s]) >= MIN_PHOTOS)
    log(f"cleaning: {len(survivors)} of {len(people)} people have at least {MIN_PHOTOS} clean photos; "
        f"{sum(len(people[s]) for s in survivors)} photos kept of {int(sum(r['downloaded'] for r in report))} downloaded")

    # --- split people into known gallery and held-out strangers
    rng.shuffle(survivors)
    n_known = min(args.known, len(survivors) - args.min_strangers)
    if n_known < 2:
        sys.exit(f"Not enough people: {len(survivors)} survivors, need more than {args.min_strangers} strangers + 2.")
    known, strangers = sorted(survivors[:n_known], key=lambda s: names[s]), survivors[n_known:]
    # Known people: ~20% of photos (at least 3) are probes, the rest gallery references.
    refs, owner, probe, probe_lab = [], [], [], []
    all_refs, all_owner = [], []
    for p, s in enumerate(known):
        rows = list(people[s])
        rng.shuffle(rows)
        k = max(3, round(0.2 * len(rows)))
        probe += rows[:k]
        probe_lab += [p] * k
        refs += rows[k:]
        owner += [p] * (len(rows) - k)
        all_refs += rows
        all_owner += [p] * len(rows)
    R, O = emb[refs], np.array(owner)
    P, PL = emb[probe], np.array(probe_lab)
    U = np.concatenate([emb[people[s]] for s in strangers])
    U_owner = np.concatenate([[i] * len(people[s]) for i, s in enumerate(strangers)])

    scores_known = best_per_person(P, R, O, len(known))
    scores_unknown = best_per_person(U, R, O, len(known))
    rank = (-scores_known).argsort(1)
    top1 = float((rank[:, 0] == PL).mean())
    top5 = float((rank[:, :5] == PL[:, None]).any(1).mean())
    log(f"closed set ({len(known)} people, {len(P)} probe photos): top-1 {top1:.2%}, top-5 {top5:.2%}")

    # Threshold: tune on a validation half (half the probe photos, half the strangers), report on the rest.
    val_k = np.array([i % 2 == 0 for i in range(len(P))])
    val_u = np.isin(U_owner, np.arange(0, len(strangers), 2))
    grid = np.round(np.arange(0.30, 0.80, 0.005), 3)
    best_t, best_bal = None, -1
    for t in grid:
        r = open_set(scores_known[val_k], PL[val_k], scores_unknown[val_u], t)
        bal = (r["known_correct"] + r["strangers_rejected"]) / 2
        if bal > best_bal:
            best_t, best_bal = float(t), bal
    test = open_set(scores_known[~val_k], PL[~val_k], scores_unknown[~val_u], best_t)
    log(f"threshold {best_t}: test known recognised {test['known_correct']:.2%}, "
        f"strangers rejected {test['strangers_rejected']:.2%}")

    metrics = {
        "people_in_gallery": len(known),
        "held_out_strangers": len(strangers),
        "people_after_cleaning": len(survivors),
        "people_in_list": len(people),
        "photos_downloaded": int(sum(r["downloaded"] for r in report)),
        "photos_after_cleaning": int(sum(len(people[s]) for s in survivors)),
        "reference_photos": len(all_refs),
        "probe_photos": len(P),
        "stranger_photos": len(U),
        "closed_set_top1": round(top1, 4),
        "closed_set_top5": round(top5, 4),
        "threshold": best_t,
        "open_set_test": {k: round(v, 4) for k, v in test.items()},
        "threshold_curve": [
            {"threshold": float(t), **{k: round(v, 4) for k, v in open_set(scores_known[~val_k], PL[~val_k],
                                                                              scores_unknown[~val_u], t).items()}}
            for t in grid[::4]
        ],
    }

    # --- export: references are all clean photos of the known people (probes included), as float16
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.out, "gallery.npz"),
        names=np.array([names[s] for s in known]),
        refs=emb[all_refs].astype(np.float16),
        owner=np.array(all_owner, dtype=np.int32),
        threshold=np.float32(best_t),
        metrics=json.dumps({k: v for k, v in metrics.items() if k != "threshold_curve"}),
    )
    with open(os.path.join(args.out, "gallery_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(DATA, "cleaning_report.csv"), "w", newline="", encoding="utf-8") as f:
        cols = sorted({k for r in report for k in r}, key=lambda k: (k not in ("slug", "name", "downloaded"), k))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(report)
    with open(os.path.join(DATA, "lookalikes.json"), "w", encoding="utf-8") as f:
        json.dump(lookalikes, f, indent=1, ensure_ascii=False)
    log(f"wrote {os.path.join(args.out, 'gallery.npz')} ({len(known)} people, {len(all_refs)} references)")
    print(json.dumps({k: v for k, v in metrics.items() if k != "threshold_curve"}, indent=2))


if __name__ == "__main__":
    main()
