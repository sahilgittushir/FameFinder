"""Clean the downloaded photos, build the face gallery, fit the "not in the list" rule
and evaluate everything on held-out data.

    python scripts/build_gallery.py [--raw data/raw]

Stages
  1. Embed     every photo: YuNet detection, keep photos with one clear face, then two models.
               FaceNet embeds each face for cleaning; ArcFace (the served model) embeds it three
               ways: as is, mirrored, and shrunk to 28 px (only used to test how the model copes
               with small, blurry faces). Cached in data/embeddings.npz.
  2. Clean     each person: drop exact and near-duplicate photos, find the person's dominant
               identity cluster (web results contain other people), drop outliers, then drop photos
               that look more like someone else in the list than like the labelled person.
  3. Split     people into the gallery and 75 held-out "strangers"; split each
               known person's photos into gallery references and probe photos.
  4. Evaluate  closed-set top-1/top-5, then fit the open-set rule (logistic model on the top score
               and its margin over the runner-up) and its cut-off on a validation half, and report
               open-set results (known people recognised, strangers rejected) on the untouched test
               half. Repeated over 8 random gallery/stranger splits to show the spread.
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
from famefinder.model import (ARTIFACT_DIR, ArcFaceEmbedder, FaceNetEmbedder, decision_features,  # noqa: E402
                              match_confidence, person_scores, unit)
from famefinder.preprocessing import FaceDetector, align_arcface, align_crop  # noqa: E402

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
N_STRANGERS = 75
EXTRA_SPLIT_SEEDS = [1, 2, 3, 4, 5, 6, 7]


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
    """Return ((FaceNet 160x160 crop, ArcFace 112x112 crop), md5) or (None, reason)."""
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
    return (align_crop(img, f0), align_arcface(img, f0)), hashlib.md5(data).hexdigest()


def low_res(crop):
    """Simulate a small, blurry face: shrink to a quarter of the side (28 px) and scale back up."""
    side = crop.shape[0] // 4
    small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, crop.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def embed_crops(facenet, arcface, pairs):
    """FaceNet embedding (for cleaning) + ArcFace as-is / mirrored / low-res (for recognition)."""
    fn = [p[0] for p in pairs]
    arc = [p[1] for p in pairs]
    return {"emb": facenet(fn), "arc": arcface(arc),
            "arc_flip": arcface([np.ascontiguousarray(c[:, ::-1]) for c in arc]),
            "arc_low": arcface([low_res(c) for c in arc])}


VIEW_KEYS = ("emb", "arc", "arc_flip", "arc_low")


def backfill_views(cache, raw_dir):
    """Caches from the FaceNet-only version lack the ArcFace views: re-detect each cached photo and add them."""
    z = dict(np.load(cache, allow_pickle=False))
    if all(k in z and len(z[k]) == len(z["emb"]) for k in VIEW_KEYS):
        return
    log(f"adding ArcFace views for {len(z['path'])} cached photos")
    facenet, arcface, pool = FaceNetEmbedder(threads=4), ArcFaceEmbedder(threads=4), ThreadPoolExecutor(4)
    parts = {k: [] for k in VIEW_KEYS[1:]}
    for i in range(0, len(z["path"]), 256):
        pairs = list(pool.map(lambda p: detect_one(os.path.join(raw_dir, str(p)))[0], z["path"][i:i + 256]))
        e = embed_crops(facenet, arcface, pairs)
        for k in parts:
            parts[k].append(e[k])
    for k in parts:
        z[k] = np.concatenate(parts[k]).astype(np.float32)
    np.savez(cache, **z)


def embed_all(raw_dir, cache):
    people = sorted(d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d)))
    if os.path.exists(cache):
        backfill_views(cache, raw_dir)
        z = np.load(cache, allow_pickle=False)
        done = set(str(s) for s in z["slug"])
        views = {k: [z[k]] for k in VIEW_KEYS}
        slugs, paths, md5s = list(z["slug"]), list(z["path"]), list(z["md5"])
        rejects = json.loads(str(z["rejects"]))
    else:
        done, views, slugs, paths, md5s, rejects = set(), {k: [] for k in VIEW_KEYS}, [], [], [], {}
    todo = [p for p in people if p not in done]
    log(f"embedding: {len(people)} people in {raw_dir}, {len(todo)} not cached yet")
    if todo:
        facenet, arcface = FaceNetEmbedder(threads=4), ArcFaceEmbedder(threads=4)
    pool = ThreadPoolExecutor(4)
    t0 = time.time()
    for i, slug in enumerate(todo, 1):
        folder = os.path.join(raw_dir, slug)
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        pairs, kept = [], []
        rej = {}
        for f, (crops, info) in zip(files, pool.map(detect_one, files)):
            if crops is None:
                rej[info] = rej.get(info, 0) + 1
            else:
                pairs.append(crops)
                kept.append((f, info))
        rejects[slug] = {"downloaded": len(files), **rej}
        if pairs:
            for k, v in embed_crops(facenet, arcface, pairs).items():
                views[k].append(v)
            for f, h in kept:
                slugs.append(slug)
                paths.append(os.path.relpath(f, raw_dir))
                md5s.append(h)
        if i % 25 == 0 or i == len(todo):
            rate = (time.time() - t0) / i
            log(f"  {i}/{len(todo)} people embedded, ~{rate * (len(todo) - i) / 60:.0f} min left")
            save_cache(cache, views, slugs, paths, md5s, rejects)
    save_cache(cache, views, slugs, paths, md5s, rejects)
    z = np.load(cache, allow_pickle=False)
    return {k: z[k] for k in VIEW_KEYS}, np.array(slugs), np.array(paths), np.array(md5s), rejects


def save_cache(cache, views, slugs, paths, md5s, rejects):
    cat = lambda a: np.concatenate(a).astype(np.float32) if a else np.zeros((0, 512), np.float32)  # noqa: E731
    np.savez(cache, **{k: cat(v) for k, v in views.items()}, slug=np.array(slugs), path=np.array(paths),
             md5=np.array(md5s), rejects=json.dumps(rejects))


# ---------------------------------------------------------------- 2. clean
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
def split_people(survivors, people, rng, names):
    """Gallery people vs held-out strangers; each known person's photos -> references + probes."""
    surv = list(survivors)
    rng.shuffle(surv)
    known, strangers = sorted(surv[:-N_STRANGERS], key=lambda s: names[s]), surv[-N_STRANGERS:]
    refs, owner, probe, lab = [], [], [], []
    for p, s in enumerate(known):
        rows = list(people[s])
        rng.shuffle(rows)
        k = max(3, round(0.2 * len(rows)))
        probe += rows[:k]
        lab += [p] * k
        refs += rows[k:]
        owner += [p] * (len(rows) - k)
    U = np.concatenate([people[s] for s in strangers])
    U_owner = np.concatenate([[i] * len(people[s]) for i, s in enumerate(strangers)])
    return dict(known=known, strangers=strangers, refs=np.array(refs), owner=np.array(owner),
                probe=np.array(probe), lab=np.array(lab), U=U,
                val_k=np.arange(len(probe)) % 2 == 0,              # validation half of the probes
                val_u=U_owner % 2 == 0)                             # validation half of the strangers (by person)


def open_set(conf_k, ok_k, conf_u, t):
    accepted = conf_k >= t
    rejected_unknown = conf_u < t
    return {
        "known_correct": float((accepted & ok_k).mean()),
        "known_wrong_person": float((accepted & ~ok_k).mean()),
        "known_rejected": float((~accepted).mean()),
        "strangers_rejected": float(rejected_unknown.mean()),
        "strangers_accepted": float((~rejected_unknown).mean()),
    }


def fit_rule(scores_k, lab, scores_u, val_k, val_u):
    """Logistic model on (top score, margin) + the cut-off with the best balanced accuracy, all on validation."""
    from sklearn.linear_model import LogisticRegression

    ok = scores_k.argmax(1) == lab
    Fk, Fu = decision_features(scores_k), decision_features(scores_u)
    lr = LogisticRegression(C=10, class_weight="balanced", max_iter=1000).fit(
        np.r_[Fk[val_k], Fu[val_u]], np.r_[ok[val_k].astype(int), np.zeros(int(val_u.sum()), int)])
    rule = {"w_top": float(lr.coef_[0, 0]), "w_gap": float(lr.coef_[0, 1]), "bias": float(lr.intercept_[0])}
    ck, cu = match_confidence(Fk, rule), match_confidence(Fu, rule)
    best_t, best_bal = 0.5, -1
    for t in np.round(np.arange(0.02, 0.99, 0.01), 2):
        r = open_set(ck[val_k], ok[val_k], cu[val_u], t)
        bal = (r["known_correct"] + r["strangers_rejected"]) / 2
        if bal > best_bal:
            best_t, best_bal = float(t), bal
    rule["confidence_needed"] = best_t
    return rule, ok, ck, cu


def evaluate_split(V, survivors, people, rng, names):
    sp = split_people(survivors, people, rng, names)
    R = V["tta"][sp["refs"]]
    n = len(sp["known"])
    sk = person_scores(V["tta"][sp["probe"]], R, sp["owner"], n)
    su = person_scores(V["tta"][sp["U"]], R, sp["owner"], n)
    rule, ok, ck, cu = fit_rule(sk, sp["lab"], su, sp["val_k"], sp["val_u"])
    vk, vu = sp["val_k"], sp["val_u"]
    test = open_set(ck[~vk], ok[~vk], cu[~vu], rule["confidence_needed"])
    # robustness: the same rule on small, blurry versions of the test faces
    lk = person_scores(V["low"][sp["probe"]], R, sp["owner"], n)
    lu = person_scores(V["low"][sp["U"]], R, sp["owner"], n)
    low = open_set(match_confidence(decision_features(lk), rule)[~vk], (lk.argmax(1) == sp["lab"])[~vk],
                   match_confidence(decision_features(lu), rule)[~vu], rule["confidence_needed"])
    rank = (-sk).argsort(1)
    return dict(split=sp, scores_k=sk, rule=rule, ok=ok, ck=ck, cu=cu, test=test, low_res_test=low,
                top1=float((rank[:, 0] == sp["lab"]).mean()),
                top5=float((rank[:, :5] == sp["lab"][:, None]).any(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(DATA, "raw"))
    ap.add_argument("--out", default=ARTIFACT_DIR)
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)

    views, slugs, paths, md5s, rejects = embed_all(args.raw, os.path.join(DATA, "embeddings.npz"))
    emb = views["emb"]   # cleaning uses FaceNet, independent of the ArcFace model that is evaluated and served
    V = {"tta": unit(unit(views["arc"]) + unit(views["arc_flip"])), "low": unit(views["arc_low"])}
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

    # --- split, fit the open-set rule on validation, evaluate on test (record split + 7 more)
    if len(survivors) < N_STRANGERS + 2:
        sys.exit(f"Not enough people: {len(survivors)} survivors, need more than {N_STRANGERS} strangers + 2.")
    res = evaluate_split(V, survivors, people, rng, names)   # rng continues from cleaning: the record split
    sp, rule, test = res["split"], res["rule"], res["test"]
    known, strangers = sp["known"], sp["strangers"]
    log(f"closed set ({len(known)} people, {len(sp['probe'])} probe photos): top-1 {res['top1']:.2%}, top-5 {res['top5']:.2%}")
    log(f"rule {rule}: test known recognised {test['known_correct']:.2%}, strangers rejected {test['strangers_rejected']:.2%}")
    runs = [res] + [evaluate_split(V, survivors, people, random.Random(sd), names) for sd in EXTRA_SPLIT_SEEDS]
    spread = {}
    for key in ("known_correct", "known_wrong_person", "strangers_rejected"):
        vals = [r["test"][key] for r in runs]
        spread[key] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    for key in ("known_correct", "strangers_rejected"):
        vals = [r["low_res_test"][key] for r in runs]
        spread["low_res_" + key] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    log(f"over {len(runs)} splits: " + ", ".join(f"{k} {v['mean']:.2%} ± {v['std']:.2%}" for k, v in spread.items()))

    vk = sp["val_k"]
    grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
    all_refs = list(sp["refs"]) + list(sp["probe"])
    all_owner = list(sp["owner"]) + list(sp["lab"])
    order = np.argsort(all_owner, kind="stable")
    all_refs, all_owner = [all_refs[i] for i in order], [int(all_owner[i]) for i in order]
    metrics = {
        "people_in_gallery": len(known),
        "held_out_strangers": len(strangers),
        "people_after_cleaning": len(survivors),
        "people_in_list": len(people),
        "photos_downloaded": int(sum(r["downloaded"] for r in report)),
        "photos_after_cleaning": int(sum(len(people[s]) for s in survivors)),
        "reference_photos": len(all_refs),
        "probe_photos": len(sp["probe"]),
        "stranger_photos": len(sp["U"]),
        "closed_set_top1": round(res["top1"], 4),
        "closed_set_top5": round(res["top5"], 4),
        "rule": rule,
        "open_set_test": {k: round(v, 4) for k, v in test.items()},
        "low_res_test": {k: round(v, 4) for k, v in res["low_res_test"].items()},
        "splits_evaluated": len(runs),
        "open_set_over_splits": spread,
        "confidence_curve": [
            {"confidence_needed": float(t), **{k: round(v, 4) for k, v in open_set(
                res["ck"][~vk], res["ok"][~vk], res["cu"][~sp["val_u"]], t).items()}}
            for t in grid
        ],
    }

    # --- export: references are all clean photos of the known people (probes included), as float16
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.out, "gallery.npz"),
        names=np.array([names[s] for s in known]),
        refs=V["tta"][all_refs].astype(np.float16),
        owner=np.array(all_owner, dtype=np.int32),
        rule=json.dumps(rule),
        metrics=json.dumps({k: v for k, v in metrics.items() if k != "confidence_curve"}),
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
    print(json.dumps({k: v for k, v in metrics.items() if k != "confidence_curve"}, indent=2))


if __name__ == "__main__":
    main()
