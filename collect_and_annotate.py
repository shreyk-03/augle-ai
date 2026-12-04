"""Collect industrial robot-arm images with Playwright, detect objects and emit COCO JSON.

Pipeline
--------
1. Playwright drives a real Chromium browser against the Wikimedia Commons API
   (MediaWiki search) to discover freely licensed images, then downloads them
   through the browser request context.
2. An open-source detector annotates every image:
   * ``grounding_dino`` (default): IDEA-Research/grounding-dino-tiny, zero-shot
     prompted with "robotic arm . industrial robot arm .".
   * ``saliency``: dependency-free OpenCV spectral-residual fallback. It is a
     heuristic, not a semantic model, and every annotation it emits is tagged
     ``attributes.detector = "saliency_fallback"``.
3. Annotations are written as COCO JSON and validated.
4. OpenCV affine augmentation (rotation/scale/translation/flip) is applied with
   exact bounding-box transformation and written to ``data/augmented``.

Usage
-----
    python collect_and_annotate.py collect --count 150
    python collect_and_annotate.py annotate --detector grounding_dino
    python collect_and_annotate.py annotate --detector saliency
    python collect_and_annotate.py augment --per-image 2
    python collect_and_annotate.py all --count 150
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except (AttributeError, ValueError):
        pass

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_IMAGES = DATA_DIR / "images"
ANN_DIR = DATA_DIR / "annotations"
AUG_DIR = DATA_DIR / "augmented"
QUERIES = [
    "industrial robot arm",
    "robotic arm factory",
    "KUKA industrial robot",
    "ABB robot arm",
    "FANUC robot",
    "articulated robot",
    "industrial robot welding",
    "robot palletizing",
    "SCARA robot",
    "delta robot",
    "robotic production line",
    "robot cell",
]
CATEGORY = {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
CATEGORIES = [
    "Industrial robots",
    "Robotic arms",
    "Industrial robot arms",
    "Robot arms",
    "Articulated robots",
]
USER_AGENT = "AugleAI-Intern-Assignment/1.0 (educational dataset; contact: local)"


# --------------------------------------------------------------------------- #
# Reproducibility helpers
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _is_valid_image(path: Path) -> bool:
    img = cv2.imread(str(path))
    return img is not None and img.size > 0


# --------------------------------------------------------------------------- #
# 1. Collection
# --------------------------------------------------------------------------- #
class CommonsPlaywrightScraper:
    """Discover and download Commons images using a headless Chromium session."""

    API = "https://commons.wikimedia.org/w/api.php"

    def __init__(self, out_dir: Path = RAW_IMAGES, seed: int = 42) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)

    def _search(self, context, query: str, limit: int = 50, offset: int = 0) -> list[str]:
        params = {
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": "6", "gsrlimit": str(limit), "gsroffset": str(offset),
            "prop": "imageinfo", "iiprop": "url|size|mime",
            "iiurlwidth": "1280",
        }
        for attempt in range(3):
            try:
                resp = context.request.get(self.API, params=params, timeout=60_000)
            except Exception as exc:
                print(f"[warn] search error {query!r}: {exc}")
                time.sleep(5 * (attempt + 1))
                continue
            if resp.ok:
                pages = resp.json().get("query", {}).get("pages", {})
                urls = []
                for page in pages.values():
                    infos = page.get("imageinfo") or []
                    if not infos:
                        continue
                    info = infos[0]
                    if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
                        continue
                    urls.append(info.get("thumburl") or info["url"])
                return urls
            if resp.status in (429, 503):
                wait = 10 * (attempt + 1)
                print(f"[warn] HTTP {resp.status} for {query!r}; retrying in {wait}s")
                time.sleep(wait)
                continue
            print(f"[warn] search failed for {query!r}: HTTP {resp.status}")
            return []
        return []

    def _download(self, context, url: str, dest: Path) -> bool:
        try:
            resp = context.request.get(url, timeout=60_000)
            if not resp.ok:
                return False
            data = resp.body()
            if len(data) < 8_000:  # icons / error pages
                return False
            dest.write_bytes(data)
            return _is_valid_image(dest)
        except Exception as exc:  # network hiccups are expected; skip image
            print(f"[warn] download failed {url[:80]}: {exc}")
            dest.unlink(missing_ok=True)
            return False

    def _category_members(self, context, category: str, limit: int = 500) -> list[str]:
        """List files in a Commons category via the MediaWiki API."""
        params = {
            "action": "query", "format": "json", "list": "categorymembers",
            "cmtitle": f"Category:{category}", "cmtype": "file",
            "cmlimit": str(min(500, limit)),
        }
        for attempt in range(3):
            try:
                resp = context.request.get(self.API, params=params, timeout=60_000)
            except Exception as exc:
                print(f"[warn] category api error {category!r}: {type(exc).__name__}", flush=True)
                time.sleep(4 * (attempt + 1))
                continue
            if resp.ok:
                members = resp.json().get("query", {}).get("categorymembers", [])
                urls = []
                for m in members:
                    title = m.get("title", "")
                    if not re.search(r"\.(jpe?g|png|webp)$", title, re.I):
                        continue
                    urls.append("https://commons.wikimedia.org/wiki/Special:FilePath/"
                                + title.split(":", 1)[-1] + "?width=1280")
                return urls
            wait = 8 * (attempt + 1)
            print(f"[warn] category api HTTP {resp.status} for {category!r}; retry in {wait}s",
                  flush=True)
            time.sleep(wait)
        return []

    def _category_urls(self, page, category: str, limit: int = 100) -> list[str]:
        """Fallback discovery: scrape a Commons category page in the browser."""
        url = f"https://commons.wikimedia.org/wiki/Category:{category}"
        try:
            page.goto(url, timeout=60_000, wait_until="domcontentloaded")
            hrefs = page.eval_on_selector_all(
                "a[href*='/wiki/File:']", "els => els.map(e => e.getAttribute('href'))")
        except Exception as exc:
            print(f"[warn] category {category!r} failed: {exc}")
            return []
        names, seen = [], set()
        for href in hrefs:
            name = href.split("/wiki/File:", 1)[-1]
            if not name or name in seen:
                continue
            if not re.search(r"\.(jpe?g|png|webp)$", name, re.I):
                continue
            seen.add(name)
            names.append(f"https://commons.wikimedia.org/wiki/Special:FilePath/{name}?width=1280")
            if len(names) >= limit:
                break
        return names

    def _mediasearch_urls(self, page, query: str, scrolls: int = 8,
                          limit: int = 120) -> list[str]:
        """Scrape rendered Commons MediaSearch results (real browser rendering)."""
        from urllib.parse import quote

        url = ("https://commons.wikimedia.org/w/index.php?title=Special:MediaSearch"
               f"&type=image&search={quote(query)}")
        try:
            page.goto(url, timeout=60_000, wait_until="domcontentloaded")
            page.wait_for_timeout(2500)
            for _ in range(scrolls):
                page.mouse.wheel(0, 4000)
                page.wait_for_timeout(700)
            srcs = page.eval_on_selector_all(
                "img[src*='upload.wikimedia.org']", "els => els.map(e => e.src)")
        except Exception as exc:
            print(f"[warn] mediasearch {query!r} failed: {type(exc).__name__}")
            return []
        urls, seen = [], set()
        for src in srcs:
            if not re.search(r"\.(jpe?g|png|webp)(/|$|\?)", src, re.I):
                continue
            full = re.sub(r"/(\d+)px-", "/1280px-", src)
            if full in seen:
                continue
            seen.add(full)
            urls.append(full)
            if len(urls) >= limit:
                break
        return urls

    def _download_batch(self, urls: list[str], target: int,
                        existing: set[str]) -> tuple[int, set[str]]:
        """Parallel HTTP download of discovered URLs (discovery itself is Playwright)."""
        import requests
        from concurrent.futures import ThreadPoolExecutor, as_completed

        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        saved = 0

        def fetch(url: str):
            try:
                resp = session.get(url, timeout=45)
                if not resp.ok or len(resp.content) < 8_000:
                    return None
                return url, resp.content
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(fetch, u) for u in urls]
            for fut in as_completed(futures):
                if len(existing) >= target:
                    break
                item = fut.result()
                if item is None:
                    continue
                url, data = item
                digest = hashlib.sha256(data).hexdigest()
                if digest in existing:
                    continue
                suffix = Path(url.split("?")[0]).suffix.lower()
                if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
                    suffix = ".jpg"
                dest = self.out_dir / f"{digest[:12]}{suffix}"
                dest.write_bytes(data)
                if not _is_valid_image(dest):
                    dest.unlink(missing_ok=True)
                    continue
                existing.add(digest)
                saved += 1
                if saved % 25 == 0:
                    print(f"[collect] saved {len(existing)}/{target}")
        return saved, existing

    def run(self, target: int = 150) -> int:
        from playwright.sync_api import sync_playwright

        existing = {_sha256(p) for p in self.out_dir.glob("*.*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                    and _is_valid_image(p)}
        print(f"[collect] {len(existing)} valid images already present, target {target}")
        if len(existing) >= target:
            return len(existing)

        candidates: list[str] = []
        seen_urls: set[str] = set()

        def add_urls(urls: Iterable[str]) -> None:
            for url in urls:
                if url not in seen_urls:
                    seen_urls.add(url)
                    candidates.append(url)

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            context = browser.new_context(user_agent=USER_AGENT)
            page = context.new_page()
            try:
                page.goto("https://commons.wikimedia.org/", timeout=60_000)
            except Exception as exc:
                print(f"[warn] landing page: {exc}")

            for category in CATEGORIES:
                urls = self._category_members(context, category)
                self.rng.shuffle(urls)
                add_urls(urls)
                print(f"[collect] category {category!r}: {len(urls)} urls "
                      f"(pool {len(candidates)})")
            for query in QUERIES:
                urls = self._search(context, query)
                self.rng.shuffle(urls)
                add_urls(urls)
                print(f"[collect] search {query!r}: {len(urls)} urls "
                      f"(pool {len(candidates)})")
            for query in QUERIES[:6]:
                urls = self._mediasearch_urls(page, query)
                self.rng.shuffle(urls)
                add_urls(urls)
                print(f"[collect] mediasearch {query!r}: {len(urls)} urls "
                      f"(pool {len(candidates)})")
            browser.close()

        print(f"[collect] downloading {len(candidates)} candidates")
        self._download_batch(candidates, target, existing)
        print(f"[collect] done: {len(existing)} valid images in {self.out_dir}")
        return len(existing)


# --------------------------------------------------------------------------- #
# 2. Detection backends
# --------------------------------------------------------------------------- #
class SaliencyFallbackDetector:
    """OpenCV spectral-residual saliency -> contours -> boxes.

    Heuristic fallback, NOT a learned semantic detector. Used only when the
    Grounding DINO weights cannot be downloaded or inference is disabled.
    """

    name = "saliency"

    def __init__(self, max_boxes: int = 3, min_area_ratio: float = 0.02) -> None:
        self.saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
        self.max_boxes = max_boxes
        self.min_area_ratio = min_area_ratio

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        h, w = image_bgr.shape[:2]
        ok, sal = self.saliency.computeSaliency(image_bgr)
        if not ok:
            return []
        sal = cv2.GaussianBlur((sal * 255).astype(np.uint8), (9, 9), 0)
        _, thresh = cv2.threshold(sal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        min_area = self.min_area_ratio * h * w
        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            boxes.append({
                "bbox": [float(x), float(y), float(bw), float(bh)],
                "score": float(min(1.0, cv2.contourArea(c) / (h * w))),
            })
            if len(boxes) >= self.max_boxes:
                break
        return boxes


class GroundingDinoDetector:
    """Zero-shot open-vocabulary detector (Apache-2.0 weights, ~700 MB)."""

    name = "grounding_dino"
    MODEL_ID = "IDEA-Research/grounding-dino-tiny"
    TEXT_PROMPT = "robotic arm. industrial robot arm. robot manipulator."

    def __init__(self, box_threshold: float = 0.30, text_threshold: float = 0.30,
                 max_side: int = 640) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.MODEL_ID)
        self.model.eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_side = max_side

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        from PIL import Image

        h0, w0 = image_bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h0, w0))
        resized = cv2.resize(image_bgr, (int(w0 * scale), int(h0 * scale)),
                             interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
        pil = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil, text=self.TEXT_PROMPT, return_tensors="pt")
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil.size[::-1]],  # (height, width)
        )[0]
        boxes = []
        for box, score in zip(results["boxes"].tolist(), results["scores"].tolist()):
            x0, y0, x1, y1 = (v / scale for v in box)
            w, h = x1 - x0, y1 - y0
            if w <= 1 or h <= 1:
                continue
            boxes.append({"bbox": [float(x0), float(y0), float(w), float(h)],
                          "score": float(score)})
        boxes.sort(key=lambda b: b["score"], reverse=True)
        return boxes[:2]


def build_detector(name: str):
    if name == "grounding_dino":
        try:
            return GroundingDinoDetector()
        except Exception as exc:
            print(f"[warn] Grounding DINO unavailable ({type(exc).__name__}: {exc}); "
                  "falling back to saliency detector.")
            return SaliencyFallbackDetector()
    return SaliencyFallbackDetector()


# --------------------------------------------------------------------------- #
# 3. COCO annotation + validation
# --------------------------------------------------------------------------- #
def clip_bbox(bbox: list[float], width: int, height: int) -> list[float] | None:
    x, y, w, h = bbox
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(width), x + w), min(float(height), y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]


def validate_coco(coco: dict) -> list[str]:
    """Return a list of human-readable problems; empty means valid."""
    errors: list[str] = []
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            errors.append(f"missing top-level key: {key}")
    if errors:
        return errors

    image_ids = [im.get("id") for im in coco["images"]]
    if len(image_ids) != len(set(image_ids)):
        errors.append("duplicate image ids")
    cat_ids = {c.get("id") for c in coco["categories"]}
    sizes = {im["id"]: (im.get("width"), im.get("height")) for im in coco["images"]}
    ann_ids = [a.get("id") for a in coco["annotations"]]
    if len(ann_ids) != len(set(ann_ids)):
        errors.append("duplicate annotation ids")

    for ann in coco["annotations"]:
        aid = ann.get("id")
        if ann.get("image_id") not in sizes:
            errors.append(f"annotation {aid}: unknown image_id")
            continue
        if ann.get("category_id") not in cat_ids:
            errors.append(f"annotation {aid}: unknown category_id")
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            errors.append(f"annotation {aid}: bbox must be [x,y,w,h]")
            continue
        x, y, w, h = bbox
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            errors.append(f"annotation {aid}: non-positive bbox {bbox}")
        width, height = sizes[ann["image_id"]]
        if width and height and (x + w > width + 0.51 or y + h > height + 0.51):
            errors.append(f"annotation {aid}: bbox exceeds image bounds")
        if ann.get("area") is not None and ann["area"] <= 0:
            errors.append(f"annotation {aid}: non-positive area")
    return errors


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


_WORKER_DETECTOR = None


def _init_worker(detector_name: str) -> None:
    global _WORKER_DETECTOR
    import torch

    torch.set_num_threads(2)
    _WORKER_DETECTOR = build_detector(detector_name)


def _detect_worker(path_str: str):
    path = Path(path_str)
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    return {"file_name": path.name, "width": w, "height": h,
            "detector": _WORKER_DETECTOR.name,
            "detections": _WORKER_DETECTOR.detect(img)}


def _detect_all(images: list[Path], detector_name: str, workers: int) -> list[dict]:
    if workers <= 1:
        detector = build_detector(detector_name)
        print(f"[annotate] detector={detector.name}")
        results = []
        for i, path in enumerate(images, 1):
            img = cv2.imread(str(path))
            if img is None:
                print(f"[warn] unreadable image skipped: {path.name}")
                continue
            h, w = img.shape[:2]
            results.append({"file_name": path.name, "width": w, "height": h,
                            "detector": detector.name,
                            "detections": detector.detect(img)})
            if i % 25 == 0:
                print(f"[annotate] {i}/{len(images)} images processed")
        return results

    ctx = mp.get_context("spawn")
    results: list[dict] = []
    with ctx.Pool(processes=workers, initializer=_init_worker,
                  initargs=(detector_name,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_detect_worker,
                                                    [str(p) for p in images]), 1):
            if res is not None:
                results.append(res)
            if i % 25 == 0:
                print(f"[annotate] {i}/{len(images)} images processed")
    return results


def annotate_images(detector_name: str, max_images: int | None = None,
                    workers: int = 1, output: Path | None = None,
                    resume: bool = False) -> Path:
    set_seed()
    out = Path(output) if output else ANN_DIR / "instances.json"
    images = sorted(RAW_IMAGES.glob("*.*"))
    images = [p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if max_images:
        images = images[:max_images]
    if not images:
        raise SystemExit(f"No images in {RAW_IMAGES}. Run: python collect_and_annotate.py collect")

    coco = None
    done_names: set[str] = set()
    if resume and out.exists():
        coco = json.loads(out.read_text(encoding="utf-8"))
        done_names = {im["file_name"] for im in coco["images"]}
        images = [p for p in images if p.name not in done_names]
        print(f"[annotate] resuming: {len(done_names)} images already annotated, "
              f"{len(images)} remaining")
    if not images:
        print(f"[annotate] nothing to do; {out} already covers all images")
        return out

    print(f"[annotate] requested detector={detector_name} images={len(images)} workers={workers}")
    results = _detect_all(images, detector_name, max(1, workers))
    results.sort(key=lambda r: r["file_name"])
    if not results:
        raise SystemExit("No readable images to annotate.")

    used_detector = results[0]["detector"]
    if coco is None:
        coco = {
            "info": {"description": "Industrial robotic arms scraped from Wikimedia Commons",
                     "detector": used_detector, "year": 2026},
            "licenses": [], "images": [], "annotations": [], "categories": [CATEGORY],
        }
    ann_id = max((a["id"] for a in coco["annotations"]), default=0) + 1
    image_id = max((im["id"] for im in coco["images"]), default=0) + 1
    empty = 0
    for res in results:
        w, h = res["width"], res["height"]
        coco["images"].append({"id": image_id, "file_name": res["file_name"],
                               "width": w, "height": h})
        if not res["detections"]:
            empty += 1
        for det in res["detections"]:
            bbox = clip_bbox(det["bbox"], w, h)
            if bbox is None:
                continue
            coco["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": CATEGORY["id"],
                "bbox": bbox,
                "area": round(bbox[2] * bbox[3], 2),
                "iscrowd": 0,
                "attributes": {"detector": used_detector, "score": round(det["score"], 4)},
            })
            ann_id += 1
        image_id += 1

    source_counts = Counter(a["attributes"]["detector"] for a in coco["annotations"])
    coco["info"]["annotation_sources"] = dict(source_counts)
    if len(source_counts) == 1:
        coco["info"]["detector"] = next(iter(source_counts))
    elif source_counts:
        coco["info"]["detector"] = "mixed"
    coco["info"]["provenance"] = (
        "grounding_dino = IDEA-Research/grounding-dino-tiny zero-shot detections; "
        "saliency = OpenCV spectral-residual heuristic proposals (not a trained model).")

    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, coco)
    errors = validate_coco(coco)
    if errors:
        print(f"[annotate] COCO validation FAILED ({len(errors)} issues), first 5:")
        for err in errors[:5]:
            print("   -", err)
    else:
        print(f"[annotate] COCO validation passed: {len(coco['images'])} images, "
              f"{len(coco['annotations'])} boxes, {empty} new images without boxes, "
              f"detector={used_detector}")
    print(f"[annotate] written to {out}")
    return out


# --------------------------------------------------------------------------- #
# 4. OpenCV affine augmentation with correct bbox transforms
# --------------------------------------------------------------------------- #
def bbox_to_corners(bbox: list[float]) -> np.ndarray:
    x, y, w, h = bbox
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def corners_to_bbox(points: np.ndarray) -> list[float]:
    xs, ys = points[:, 0], points[:, 1]
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min()), float(ys.max() - ys.min())]


def transform_bboxes_affine(bboxes: Iterable[list[float]], matrix: np.ndarray,
                            width: int, height: int) -> list[list[float] | None]:
    """Map each xywh box through a 2x3 affine matrix and clip to the canvas."""
    out: list[list[float] | None] = []
    for bbox in bboxes:
        corners = bbox_to_corners(bbox)
        ones = np.ones((4, 1), dtype=np.float32)
        mapped = np.hstack([corners, ones]) @ matrix.T
        out.append(clip_bbox(corners_to_bbox(mapped), width, height))
    return out


def make_affine(rng: random.Random, width: int, height: int, flip: bool,
                max_rotate: float = 10.0, scale_range: tuple[float, float] = (0.9, 1.1),
                max_shift: float = 0.05) -> np.ndarray:
    angle = rng.uniform(-max_rotate, max_rotate)
    scale = rng.uniform(*scale_range)
    tx = rng.uniform(-max_shift, max_shift) * width
    ty = rng.uniform(-max_shift, max_shift) * height
    rot = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    rot[:, 2] += (tx, ty)
    if flip:
        flip_m = np.array([[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        rot = np.vstack([rot, [0.0, 0.0, 1.0]])
        flip_m = np.vstack([flip_m, [0.0, 0.0, 1.0]])
        rot = (flip_m @ rot)[:2]
    return rot.astype(np.float32)


def augment_dataset(per_image: int = 2, seed: int = 42, size: int = 512,
                    out_dir: Path | None = None) -> Path:
    rng = random.Random(seed)
    out_root = Path(out_dir) if out_dir else AUG_DIR
    src_json = ANN_DIR / "instances.json"
    if not src_json.exists():
        raise SystemExit(f"Missing {src_json}. Run annotate first.")
    coco = json.loads(src_json.read_text(encoding="utf-8"))
    by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    out_json = out_root / "instances.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    aug_images, aug_anns = [], []
    new_id, ann_id = 1, 1
    preview_tiles: list[np.ndarray] = []

    for im in coco["images"]:
        src = RAW_IMAGES / im["file_name"]
        img = cv2.imread(str(src))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = [a["bbox"] for a in by_image.get(im["id"], [])]
        for k in range(per_image):
            flip = rng.random() < 0.5
            matrix = make_affine(rng, w, h, flip)
            warped = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
            warped = cv2.resize(warped, (size, size), interpolation=cv2.INTER_AREA)
            sx, sy = size / w, size / h
            scaled = np.array([[sx, 0, 0], [0, sy, 0]], dtype=np.float32)
            full = np.vstack([scaled @ np.vstack([matrix, [0, 0, 1]]), [0, 0, 1]])[:2]
            new_boxes = transform_bboxes_affine(boxes, full, size, size)

            fname = f"{Path(im['file_name']).stem}_aug{k}.jpg"
            cv2.imwrite(str(out_root / "images" / fname), warped,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            aug_images.append({"id": new_id, "file_name": f"images/{fname}",
                               "width": size, "height": size})
            for box in new_boxes:
                if box is None:
                    continue
                aug_anns.append({
                    "id": ann_id, "image_id": new_id, "category_id": CATEGORY["id"],
                    "bbox": [round(v, 2) for v in box],
                    "area": round(box[2] * box[3], 2), "iscrowd": 0,
                    "attributes": {"augmentation": ["affine", "flip" if flip else "noflip"]},
                })
                ann_id += 1
            if len(preview_tiles) < 16:
                tile = warped.copy()
                for box in new_boxes:
                    if box:
                        x, y, bw, bh = [int(round(v)) for v in box]
                        cv2.rectangle(tile, (x, y), (x + bw, y + bh), (0, 220, 60), 2)
                preview_tiles.append(tile)
            new_id += 1

    aug_coco = {"images": aug_images, "annotations": aug_anns,
                "categories": coco["categories"]}
    write_json(out_json, aug_coco)
    errors = validate_coco(aug_coco)
    if errors:
        print(f"[augment] validation FAILED: {errors[:5]}")
    else:
        print(f"[augment] validation passed: {len(aug_images)} images, {len(aug_anns)} boxes")

    if preview_tiles:
        while len(preview_tiles) % 4:
            preview_tiles.append(np.zeros_like(preview_tiles[0]))
        rows = [np.hstack(preview_tiles[i:i + 4]) for i in range(0, len(preview_tiles), 4)]
        grid = np.vstack(rows)
        preview_path = (Path(out_dir) if out_dir else DATA_DIR) / "augmentation_preview.jpg"
        cv2.imwrite(str(preview_path), grid)
        print(f"[augment] preview grid -> {preview_path}")
    print(f"[augment] written to {out_json}")
    return out_json


def merge_coco_overrides(base_path: Path, override_path: Path, output_path: Path) -> Path:
    """Replace annotations for images present in ``override`` (by file_name)."""
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    override = json.loads(Path(override_path).read_text(encoding="utf-8"))
    override_names = {im["file_name"] for im in override["images"]}
    replaced_ids = {im["id"] for im in base["images"] if im["file_name"] in override_names}
    base["annotations"] = [a for a in base["annotations"] if a["image_id"] not in replaced_ids]
    next_ann = max((a["id"] for a in base["annotations"]), default=0) + 1
    moved = 0
    for ann in override["annotations"]:
        base["annotations"].append({**ann, "id": next_ann})
        next_ann += 1
        moved += 1
    for im in override["images"]:
        match = next((b for b in base["images"] if b["file_name"] == im["file_name"]), None)
        if match is None:
            base["images"].append(im)
    base.setdefault("info", {})["merged_override"] = str(override_path)
    source_counts = Counter(a.get("attributes", {}).get("detector", "unknown")
                            for a in base["annotations"])
    base["info"]["annotation_sources"] = dict(source_counts)
    base["info"]["detector"] = ("mixed" if len(source_counts) > 1
                                else (next(iter(source_counts)) if source_counts else "none"))
    base["info"]["provenance"] = (
        "grounding_dino = IDEA-Research/grounding-dino-tiny zero-shot detections; "
        "saliency = OpenCV spectral-residual heuristic proposals (not a trained model).")
    write_json(Path(output_path), base)
    errors = validate_coco(base)
    print(f"[merge] replaced {len(replaced_ids)} image ids with {moved} override boxes; "
          f"validation {'passed' if not errors else 'FAILED: ' + str(errors[:3])}")
    return Path(output_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="scrape images with Playwright")
    p_collect.add_argument("--count", type=int, default=150)
    p_collect.add_argument("--seed", type=int, default=42)

    p_ann = sub.add_parser("annotate", help="detect objects and write COCO JSON")
    p_ann.add_argument("--detector", choices=["grounding_dino", "saliency"],
                       default="grounding_dino")
    p_ann.add_argument("--max-images", type=int, default=None)
    p_ann.add_argument("--workers", type=int, default=1,
                       help="parallel detection processes")
    p_ann.add_argument("--output", default=None, help="COCO output path")
    p_ann.add_argument("--resume", action="store_true",
                       help="keep existing output and annotate only unseen images")

    p_aug = sub.add_parser("augment", help="OpenCV affine augmentation")
    p_aug.add_argument("--per-image", type=int, default=2)
    p_aug.add_argument("--size", type=int, default=512)
    p_aug.add_argument("--out-dir", default=None,
                       help="output folder (default data/augmented)")

    p_all = sub.add_parser("all", help="collect + annotate + augment")
    p_all.add_argument("--count", type=int, default=150)
    p_all.add_argument("--detector", choices=["grounding_dino", "saliency"],
                       default="grounding_dino")
    p_all.add_argument("--workers", type=int, default=1)

    p_merge = sub.add_parser("merge", help="merge override COCO boxes into base COCO")
    p_merge.add_argument("--base", required=True)
    p_merge.add_argument("--override", required=True)
    p_merge.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    set_seed(getattr(args, "seed", 42))

    try:
        if args.command == "collect":
            CommonsPlaywrightScraper(seed=args.seed).run(args.count)
        elif args.command == "annotate":
            annotate_images(args.detector, args.max_images, args.workers,
                            output=args.output, resume=args.resume)
        elif args.command == "augment":
            augment_dataset(args.per_image, size=args.size, out_dir=args.out_dir)
        elif args.command == "merge":
            merge_coco_overrides(Path(args.base), Path(args.override), Path(args.output))
        elif args.command == "all":
            CommonsPlaywrightScraper().run(args.count)
            annotate_images(args.detector, workers=args.workers)
            augment_dataset()
    except KeyboardInterrupt:
        print("\n[aborted]")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
