"""Download candidate photos for every person in scripts/celebrities.txt.

Photos go to data/raw/<person_slug>/ (gitignored, never committed). The script is resumable:
people who already have enough photos are skipped, so you can stop it with Ctrl+C and run it again.

Usage (from the repo root, inside the venv):
    python scripts/download_images.py --limit 5      # quick test on the first 5 people
    python scripts/download_images.py                # everyone (a few hours, unattended)

Sources: Bing Images via icrawler, falling back to DuckDuckGo Images when Bing returns too few.
"""
import argparse
import hashlib
import logging
import os
import random
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LIST_PATH = os.path.join(ROOT, "scripts", "celebrities.txt")
RAW_DIR = os.path.join(ROOT, "data", "raw")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def read_people(path=LIST_PATH):
    people, seen = [], set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, hint = (p.strip() for p in line.partition("|"))
        slug = slugify(name)
        if slug in seen:
            continue
        seen.add(slug)
        people.append({"name": name, "hint": hint, "slug": slug})
    return people


def count_images(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))


def bing(query, folder, n):
    from icrawler.builtin import BingImageCrawler

    crawler = BingImageCrawler(downloader_threads=6, storage={"root_dir": folder}, log_level=logging.CRITICAL)
    crawler.crawl(keyword=query, max_num=n, filters={"type": "photo"}, file_idx_offset="auto")


def duckduckgo(query, folder, n):
    import requests
    from ddgs import DDGS

    results = DDGS().images(query, max_results=n * 2, type_image="photo")
    urls = [r["image"] for r in results if r.get("image")]

    def fetch(url):
        try:
            r = requests.get(url, timeout=12, headers={"User-Agent": UA})
            if r.status_code != 200 or len(r.content) < 8000 or not r.headers.get("content-type", "").startswith("image"):
                return
            name = "ddg_" + hashlib.md5(url.encode()).hexdigest()[:12] + ".jpg"
            with open(os.path.join(folder, name), "wb") as f:
                f.write(r.content)
        except Exception:
            pass

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, urls[: n * 2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-person", type=int, default=40, help="photos to download per person")
    ap.add_argument("--limit", type=int, default=0, help="only the first N people (for a quick test)")
    args = ap.parse_args()

    people = read_people()
    if args.limit:
        people = people[: args.limit]
    os.makedirs(RAW_DIR, exist_ok=True)
    target, start = args.per_person, time.time()
    print(f"{len(people)} people, {target} photos each -> {RAW_DIR}", flush=True)

    for i, p in enumerate(people, 1):
        folder = os.path.join(RAW_DIR, p["slug"])
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "_name.txt"), "w", encoding="utf-8") as f:
            f.write(p["name"])
        have = count_images(folder)
        if have >= target * 0.75:
            print(f"[{i}/{len(people)}] {p['name']}: already has {have}, skipping", flush=True)
            continue
        query = " ".join(x for x in (p["name"], p["hint"], "face photo") if x)
        try:
            bing(query, folder, target)
        except Exception as e:
            print(f"    bing failed: {e}", flush=True)
        if count_images(folder) < target * 0.5:
            try:
                duckduckgo(query, folder, target)
            except Exception as e:
                print(f"    duckduckgo failed: {e}", flush=True)
        got = count_images(folder)
        elapsed = time.time() - start
        eta = elapsed / i * (len(people) - i) / 60
        print(f"[{i}/{len(people)}] {p['name']}: {got} photos   (about {eta:.0f} min left)", flush=True)
        time.sleep(random.uniform(0.5, 1.5))  # be polite to the image search

    total = sum(count_images(os.path.join(RAW_DIR, p["slug"])) for p in people)
    print(f"Done: {total} photos for {len(people)} people in {(time.time() - start) / 60:.0f} min.")


if __name__ == "__main__":
    sys.exit(main())
