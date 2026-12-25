"""Turns a checked dataset into Ultralytics training folders, tile by tile, with the package's preprocessing.

Train and val items are cut into tiles with exactly the preprocessing the inference engine uses, so training sees
the same pixels the engine will feed the model. Test items never enter these folders.

    classify  cls/{train,val}/{NNN_class}/{item}_t{k}.png       (folders sort in class index order)
    segment   seg/images/{train,val}/{item}_t{k}.png, seg/labels/...txt (polygons), seg/data.yaml
    detect    det/images/{train,val}/{item}_t{k}.png, det/labels/...txt (boxes),    det/data.yaml

Segment and detect labels come from the class-index masks: each connected component (8-connected) of one class is
one instance; 255 (ignore) is never an instance. An instance cut by a tile border gives one polygon per piece in that
tile (segment) and one box around its pixels in that tile (detect). Every classification tile gets its item's class.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from .dataset import Dataset, DsItem
from .imageio import read_grey, read_mask, write_png
from .preprocess import plan_for, scaled_pixels, tile_pixels
from .split import TRAIN, VAL

SUBDIR = {"classify": "cls", "segment": "seg", "detect": "det"}


def class_folder(index: int, name: str, width: int = 3) -> str:
    """Folder name of a class: its index first, so the folders' sorted order is the class index order."""
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", name.strip()) or "class"
    return f"{index:0{width}d}_{safe}"


def components(mask: np.ndarray, value_to_class: dict[int, int]) -> tuple[np.ndarray, dict[int, int]]:
    """Instance ids (int32, 0 = none) from a class-index mask, and the model class of each id.

    Each 8-connected component of one mask value is one instance. Values not in `value_to_class` (0, 255) are none.
    """
    import cv2

    ids = np.zeros(mask.shape, dtype=np.int32)
    classes: dict[int, int] = {}
    next_id = 1
    for value in sorted(int(v) for v in np.unique(mask)):
        if value not in value_to_class:
            continue
        n, labels = cv2.connectedComponents((mask == value).astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
        if n <= 1:
            continue
        sel = labels > 0
        ids[sel] = labels[sel] + (next_id - 1)
        for k in range(n - 1):
            classes[next_id + k] = value_to_class[value]
        next_id += n - 1
    return ids, classes


def downscale_ids(ids: np.ndarray, plan) -> np.ndarray:
    """Instance ids at the shrunk size: each shrunk pixel takes the id under its centre (as the proof of concept)."""
    if not plan.downscaled:
        return ids
    h, w = ids.shape
    sw, sh = plan.scaled_width, plan.scaled_height
    oy = np.minimum(h - 1, ((np.arange(sh) + 0.5) * h / sh).astype(np.int64))
    ox = np.minimum(w - 1, ((np.arange(sw) + 0.5) * w / sw).astype(np.int64))
    return ids[oy[:, None], ox[None, :]]


def cut_tile(ids: np.ndarray, plan, tile) -> np.ndarray:
    size = tile.size
    out = np.zeros((size, size), dtype=ids.dtype)
    sh, sw = ids.shape
    x0, y0 = max(0, tile.x), max(0, tile.y)
    x1, y1 = min(sw, tile.x + size), min(sh, tile.y + size)
    if x1 > x0 and y1 > y0:
        out[y0 - tile.y: y1 - tile.y, x0 - tile.x: x1 - tile.x] = ids[y0:y1, x0:x1]
    return out


def mask_to_polygons(mask: np.ndarray) -> list[np.ndarray]:
    """Outer contours of a binary mask as polygons (one per piece). One- or two-point pieces become pixel squares."""
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        pts = c.reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0) + 1
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        polys.append(pts)
    return polys


def polygon_lines(ids_tile: np.ndarray, inst_class: dict[int, int], size: int) -> list[str]:
    """YOLO segmentation label lines, 'class x1 y1 x2 y2 ...' normalised to the tile."""
    lines = []
    for inst in sorted(int(v) for v in np.unique(ids_tile) if v != 0):
        for poly in mask_to_polygons(ids_tile == inst):
            coords = " ".join(f"{v / size:.6f}" for v in poly.reshape(-1))
            lines.append(f"{inst_class[inst]} {coords}")
    return lines


def _fmt6(v: float) -> str:
    """Like .NET's "0.######": up to six decimals, no trailing zeros."""
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def box_lines(ids_tile: np.ndarray, inst_class: dict[int, int], size: int) -> list[str]:
    """YOLO detection label lines, one per instance present in the tile: 'class cx cy w h' normalised."""
    lines = []
    for inst in sorted(int(v) for v in np.unique(ids_tile) if v != 0):
        ys, xs = np.nonzero(ids_tile == inst)
        x0, x1 = float(xs.min()), float(xs.max() + 1)
        y0, y1 = float(ys.min()), float(ys.max() + 1)
        lines.append(f"{inst_class[inst]} {_fmt6((x0 + x1) / 2 / size)} {_fmt6((y0 + y1) / 2 / size)} "
                     f"{_fmt6((x1 - x0) / size)} {_fmt6((y1 - y0) / size)}")
    return lines


def truth_boxes(mask: np.ndarray, value_to_class: dict[int, int]) -> list[tuple[int, int, int, int, int]]:
    """Ground-truth boxes of an item, (model class, x0, y0, x1, y1) in image pixels, one per instance."""
    ids, classes = components(mask, value_to_class)
    boxes = []
    for inst in sorted(classes):
        ys, xs = np.nonzero(ids == inst)
        boxes.append((classes[inst], int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return boxes


def value_to_model_class(ds: Dataset, task: str) -> dict[int, int]:
    """Mask value (dataset class index + 1) -> model class index, for the classes the job learns."""
    return {c.index + 1: k for k, c in enumerate(ds.job_classes(task))}


def build(ds: Dataset, task: str, spec: dict, out_dir: Path, check=None, log=print) -> dict:
    """Writes the training folders for `task` under out_dir and returns a summary (counts and warnings).

    `check` is called between items (cancel and pause); it may raise to stop.
    """
    out_dir = Path(out_dir)
    sub = out_dir / SUBDIR[task]
    if sub.exists():
        shutil.rmtree(sub)
    items = ds.job_items(task)
    classes = ds.job_classes(task)
    used = [i for i in items if i.split in (TRAIN, VAL)]
    size = int(spec["tileSize"])
    width = max(3, len(str(len(classes) - 1)))
    folders = [class_folder(k, c.name, width) for k, c in enumerate(classes)]
    folder_of = {c.name: folders[k] for k, c in enumerate(classes)}
    value_map = value_to_model_class(ds, task)

    summary = {
        "task": task, "tileSize": size, "classes": [c.name for c in classes], "classFolders": folders,
        "items": ds.counts(items), "tiles": {TRAIN: 0, VAL: 0}, "labels": {TRAIN: 0, VAL: 0},
        "backgroundTiles": {TRAIN: 0, VAL: 0}, "downscaled": 0, "smallestScale": 1.0, "multiTile": 0,
        "warnings": [],
    }
    if task == "classify":
        for s in (TRAIN, VAL):
            for f in folders:
                (sub / s / f).mkdir(parents=True, exist_ok=True)
    else:
        for s in (TRAIN, VAL):
            (sub / "images" / s).mkdir(parents=True, exist_ok=True)
            (sub / "labels" / s).mkdir(parents=True, exist_ok=True)

    for n, item in enumerate(used):
        if check is not None:
            check()
        _write_item(item, task, spec, sub, folder_of, value_map, summary)
        if (n + 1) % 50 == 0 or n + 1 == len(used):
            log(f"training set: {n + 1} / {len(used)} items written")

    if summary["tiles"][VAL] == 0:
        _copy_train_to_val(sub, task)
        summary["tiles"][VAL] = summary["tiles"][TRAIN]
        summary["valIsTrain"] = True
        summary["warnings"].append("No validation item: validation uses the training tiles, so its figures are "
                                   "optimistic and early stopping sees no held-out data.")
    if task != "classify":
        lines = [f"path: {json.dumps(sub.resolve().as_posix())}", "train: images/train", "val: images/val", "names:"]
        lines += [f"  {k}: {json.dumps(folders[k])}" for k in range(len(folders))]
        (sub / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        summary["data"] = str(sub / "data.yaml")
        if summary["labels"][VAL] == 0:
            summary["warnings"].append("The validation tiles have no labelled region: training cannot measure "
                                       f"{task} quality.")
    else:
        summary["data"] = str(sub)
    if summary["downscaled"]:
        summary["warnings"].append(
            f"{summary['downscaled']} item(s) needed more than {spec['maxTiles']} tiles and were shrunk "
            f"(smallest scale {summary['smallestScale']:.2f}); fine detail in them may be lost.")
    if summary["multiTile"] and task == "classify":
        summary["warnings"].append(
            f"{summary['multiTile']} item(s) span several tiles. Every tile gets the item's class, also a tile that "
            "shows only background.")
    n_items = len(items)
    if n_items < 50 * max(1, len(classes)):
        summary["warnings"].append(f"Small dataset ({n_items} items for {len(classes)} classes): training is "
                                   "exploratory and the test figures have wide uncertainty.")
    return summary


def _write_item(item: DsItem, task: str, spec: dict, sub: Path, folder_of: dict, value_map: dict, summary: dict):
    image = read_grey(item.path)
    plan = plan_for(image, spec)
    if plan.downscaled:
        summary["downscaled"] += 1
        summary["smallestScale"] = min(summary["smallestScale"], plan.scale_factor)
    if len(plan.tiles) > 1:
        summary["multiTile"] += 1
    scaled = scaled_pixels(image, plan)
    ids = classes = None
    if task != "classify":
        ids, classes = components(read_mask(item.mask_path), value_map)
        ids = downscale_ids(ids, plan)
    split = item.split
    for tile in plan.tiles:
        name = f"{item.position:05d}_t{tile.index}"
        px = tile_pixels(scaled, plan, tile)
        if task == "classify":
            write_png(sub / split / folder_of[item.cls] / (name + ".png"), px)
        else:
            write_png(sub / "images" / split / (name + ".png"), px)
            cut = cut_tile(ids, plan, tile)
            lines = polygon_lines(cut, classes, tile.size) if task == "segment" else box_lines(cut, classes, tile.size)
            (sub / "labels" / split / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                  encoding="utf-8")
            summary["labels"][split] += len(lines)
            if not lines:
                summary["backgroundTiles"][split] += 1
        summary["tiles"][split] += 1


def _copy_train_to_val(sub: Path, task: str) -> None:
    if task == "classify":
        for folder in (sub / TRAIN).iterdir():
            for f in folder.iterdir():
                shutil.copyfile(f, sub / VAL / folder.name / f.name)
    else:
        for kind in ("images", "labels"):
            for f in (sub / kind / TRAIN).iterdir():
                shutil.copyfile(f, sub / kind / VAL / f.name)
