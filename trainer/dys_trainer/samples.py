"""Synthetic sample datasets for tests, CI and trying the service: grey "fabric" images with dark dots and lines.

Every image is generated from a seed; no real images are used. Each class draws its own kind of mark:

    Dot    one to three dark round spots
    Line   one thin dark or light line
    Blot   (optional) a large faint patch, meant to be marked classificationOnly

Masks hold 0 for background, class index + 1 on the marks, and 255 on a small "ignore" patch in some images.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .common import sha256_bytes, sha256_file

DEFAULT_CLASSES = ("Dot", "Line")


def fabric(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """A plain woven-looking grey background (float, about 100 to 160)."""
    base = rng.uniform(115, 145)
    period = rng.uniform(5.0, 8.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    weave = 6.0 * np.sin(2 * math.pi * xx / period) * np.sin(2 * math.pi * yy / period)
    shade = 8.0 * (xx / max(1, w - 1) - 0.5) * rng.uniform(-1, 1)
    noise = rng.normal(0, 3.0, size=(h, w))
    return base + weave + shade + noise


def _draw_dot(rng, img, mask, value):
    import cv2

    h, w = img.shape
    for _ in range(int(rng.integers(1, 4))):
        r = int(rng.integers(4, 11))
        cx, cy = int(rng.integers(r + 2, max(r + 3, w - r - 2))), int(rng.integers(r + 2, max(r + 3, h - r - 2)))
        spot = np.zeros((h, w), np.uint8)
        cv2.circle(spot, (cx, cy), r, 1, -1)
        img[spot > 0] -= rng.uniform(45, 70)
        mask[spot > 0] = value


def _draw_line(rng, img, mask, value):
    import cv2

    h, w = img.shape
    angle = rng.uniform(0, math.pi)
    length = rng.uniform(0.5, 0.9) * math.hypot(w, h) / 2
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    dx, dy = math.cos(angle) * length, math.sin(angle) * length
    p0 = (int(round(cx - dx)), int(round(cy - dy)))
    p1 = (int(round(cx + dx)), int(round(cy + dy)))
    line = np.zeros((h, w), np.uint8)
    cv2.line(line, p0, p1, 1, int(rng.integers(2, 4)))
    sign = -1 if rng.random() < 0.7 else 1
    img[line > 0] += sign * rng.uniform(45, 65)
    mask[line > 0] = value


def _draw_blot(rng, img, mask, value):
    import cv2

    h, w = img.shape
    blot = np.zeros((h, w), np.uint8)
    cv2.ellipse(blot, (w // 2, h // 2), (max(4, w // 3), max(4, h // 4)), rng.uniform(0, 180), 0, 360, 1, -1)
    img[blot > 0] -= rng.uniform(12, 20)
    mask[blot > 0] = value


DRAW = {"Dot": _draw_dot, "Line": _draw_line, "Blot": _draw_blot}


def make_image(rng: np.random.Generator, kind: str, class_value: int, w: int, h: int, ignore_patch: bool):
    img = fabric(rng, w, h)
    mask = np.zeros((h, w), np.uint8)
    DRAW[kind](rng, img, mask, class_value)
    if ignore_patch:
        x0, y0 = int(rng.integers(0, max(1, w - 12))), int(rng.integers(0, max(1, h - 12)))
        patch = mask[y0:y0 + 10, x0:x0 + 10]
        patch[patch == 0] = 255
    return np.clip(np.floor(img + 0.5), 0, 255).astype(np.uint8), mask


def write_dataset_json(out_dir: Path, doc: dict) -> str:
    """Writes dataset.json (UTF-8, no BOM) and returns the SHA-256 of its bytes."""
    data = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    (Path(out_dir) / "dataset.json").write_bytes(data)
    return sha256_bytes(data)


def generate_dataset(out_dir, per_class: int = 12, classes=DEFAULT_CLASSES, seed: int = 0, masks: bool = True,
                     classification_only=(), size_range=(96, 300), long_every: int = 7, name: str = "sample",
                     version: int = 1, split: dict | None = None, jpeg_every: int = 0) -> dict:
    """Writes a dataset version folder and returns {'path', 'sha256', 'doc'}.

    `long_every`: every n-th image is long and thin, so it needs several tiles. `jpeg_every`: every n-th image is
    stored as JPEG (0 = all PNG).
    """
    from .imageio import write_png

    import cv2

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if masks:
        (out / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    doc_classes = [{"index": i, "name": c} for i, c in enumerate(classes)]
    for c in doc_classes:
        if c["name"] in classification_only:
            c["classificationOnly"] = True
    items = []
    n = 0
    for ci, cls in enumerate(classes):
        kind = cls if cls in DRAW else ("Dot", "Line", "Blot")[ci % 3]
        for k in range(per_class):
            n += 1
            if long_every and n % long_every == 0:
                w, h = int(rng.integers(60, 90)), int(rng.integers(700, 900))
            else:
                w, h = int(rng.integers(*size_range)), int(rng.integers(*size_range))
            img, mask = make_image(rng, kind, ci + 1, w, h, ignore_patch=(n % 5 == 0))
            iid = f"{n:04d}"
            ext = "jpg" if jpeg_every and n % jpeg_every == 0 else "png"
            rel = f"images/{iid}.{ext}"
            if ext == "jpg":
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                buf.tofile(str(out / rel))
            else:
                write_png(out / rel, img)
            item = {"id": iid, "file": rel, "name": f"{cls.lower()}_{k:03d}.{ext}",
                    "sha256": sha256_file(out / rel), "class": cls}
            if masks:
                write_png(out / f"masks/{iid}.png", mask)
                item["mask"] = f"masks/{iid}.png"
            items.append(item)
    doc = {
        "format": "dys-dataset-1",
        "name": name,
        "version": version,
        "createdUtc": "2026-01-01T00:00:00Z",
        "classes": doc_classes,
        "split": split or {"rule": "file-hash-1", "testPercent": 20, "valPercent": 15, "minImagesToTest": 4},
        "items": items,
    }
    sha = write_dataset_json(out, doc)
    return {"path": str(out), "sha256": sha, "doc": doc}
