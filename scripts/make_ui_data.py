"""Build the small data files the demo page uses, from the gallery and the embedding cache.

    python scripts/make_ui_data.py

artifacts/people.json   every gallery person: category (from celebrities.txt), number of reference
                        photos, and the gallery's closest lookalike (cosine similarity of average faces)
artifacts/compare.json  the "same person?" cut-off for comparing two photos, calibrated on pairs of
                        photos: fitted on half of the people, reported on the other half
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from famefinder.model import Gallery, unit  # noqa: E402

ART = os.path.join(ROOT, "artifacts")
FAR_TARGET = 0.001
# Friendlier labels for the list's section headers (the first section also holds South Indian stars and creators).
LABELS = {"Indian film (Hindi)": "Indian film & entertainment", "Indian public life and business": "Indian public life",
          "Hollywood actors": "Hollywood & world cinema"}   # at most 1 in 1,000 pairs of different people called "same person"


def categories():
    out, section = {}, "Other"
    for line in open(os.path.join(ROOT, "scripts", "celebrities.txt"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            head = line[1:].strip()
            if head and not head.startswith(("FameFinder", '"Name', "Lines")):
                section = LABELS.get(head, head)
            continue
        out.setdefault(line.split("|")[0].strip(), section)
    return out


def people_index():
    g = Gallery()
    cats = categories()
    sims = g.centroids @ g.centroids.T
    np.fill_diagonal(sims, -1)
    counts = np.bincount(g.owner, minlength=len(g.names))
    people = []
    for i, name in enumerate(g.names):
        j = int(sims[i].argmax())
        people.append({"name": str(name), "category": cats.get(str(name), "Other"), "photos": int(counts[i]),
                       "lookalike": str(g.names[j]), "lookalike_similarity": round(float(sims[i, j]), 3)})
    people.sort(key=lambda p: p["name"])
    json.dump({"people": people}, open(os.path.join(ART, "people.json"), "w"), indent=1)
    print(f"people.json: {len(people)} people")


def calibrate_compare(cache=os.path.join(ROOT, "data", "embeddings.npz"), seed=0):
    z = np.load(cache, allow_pickle=False)
    E = unit(unit(z["arc"]) + unit(z["arc_flip"]))
    slug = z["slug"]
    rng = np.random.default_rng(seed)
    everyone = np.unique(slug)
    rng.shuffle(everyone)
    fit_half = np.isin(slug, everyone[: len(everyone) // 2])

    def pairs(mask):
        idx = np.where(mask)[0]
        by = {}
        for k in idx:
            by.setdefault(slug[k], []).append(k)
        gi, gj = [], []
        for ks in by.values():
            if len(ks) < 2:
                continue
            for _ in range(60):
                a, b = rng.choice(ks, 2, replace=False)
                gi.append(a)
                gj.append(b)
        i, j = rng.choice(idx, 60000), rng.choice(idx, 60000)
        diff = slug[i] != slug[j]
        return (E[gi] * E[gj]).sum(1), (E[i[diff]] * E[j[diff]]).sum(1)

    same_fit, diff_fit = pairs(fit_half)
    same_test, diff_test = pairs(~fit_half)
    t = float(np.quantile(diff_fit, 1 - FAR_TARGET))
    out = {"threshold": round(t, 4), "unsure_below": round(t - 0.08, 4),
           "same_person_accepted": round(float((same_test >= t).mean()), 4),
           "different_people_accepted": round(float((diff_test >= t).mean()), 5),
           "test_pairs": {"same": int(len(same_test)), "different": int(len(diff_test))}}
    json.dump(out, open(os.path.join(ART, "compare.json"), "w"), indent=1)
    print("compare.json:", out)


if __name__ == "__main__":
    people_index()
    calibrate_compare()
