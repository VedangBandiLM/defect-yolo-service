"""Scores the exported ONNX model on the test items and writes report.json's test figures and check.json.

Figures follow the proof of concept's evaluation:
  * per item: the truth is the item's class, the prediction the engine's class (segment and detect: the class of the
    best region, none when nothing was found); confusion matrix, accuracy, per-class precision, recall and F1 with a
    95 % Wilson interval of the recall, and macro F1 over the classes with test items;
  * segment and detect boxes: each found box is matched to at most one truth box of the same class (greedy, highest
    score first, IoU at least the threshold); AP is the area under the precision-recall curve over all points with
    monotone precision (VOC 2010+). mAP50 averages AP at IoU 0.5 over the classes with truth boxes; mAP50-95 averages
    mAP over IoU 0.50, 0.55, ..., 0.95. Only regions above the package's score threshold count, so these are lower
    bounds of Ultralytics' figures.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from .dataset import Dataset, DsItem, safe_file_stem
from .engine import STATUS_ERROR, STATUS_NOTHING, STATUS_UNCERTAIN, Engine, Region
from .imageio import read_grey, read_mask
from .trainset import truth_boxes, value_to_model_class

NO_PREDICTION = "(none)"
IOU_THRESHOLDS = [round(0.5 + 0.05 * k, 2) for k in range(10)]


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z = 1.96
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def classification_figures(pairs: list[tuple[str, str | None]], model_classes: list[str], with_none: bool) -> dict:
    """Confusion matrix and per-class figures from (truth, prediction) pairs; prediction None = nothing predicted."""
    labels = list(model_classes)
    for t in sorted({p[0] for p in pairs}):
        if t not in labels:
            labels.append(t)
    if with_none or any(p[1] is None for p in pairs):
        labels.append(NO_PREDICTION)
    index = {name: k for k, name in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for truth, pred in pairs:
        matrix[index[truth]][index[pred if pred is not None else NO_PREDICTION]] += 1
    correct = sum(1 for t, p in pairs if t == p)
    per_class = []
    warnings = []
    for cls in labels:
        if cls == NO_PREDICTION:
            continue
        support = sum(1 for t, _ in pairs if t == cls)
        predicted = sum(1 for _, p in pairs if p == cls)
        tp = sum(1 for t, p in pairs if t == cls and p == cls)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lo, hi = wilson(tp, support)
        per_class.append({"name": cls, "support": support, "predicted": predicted, "truePositives": tp,
                          "precision": precision, "recall": recall, "f1": f1, "recallLow": lo, "recallHigh": hi})
        if 0 < support < 10:
            warnings.append(f"{cls}: {support} test item(s); recall {recall:.0%} could be anywhere from {lo:.0%} "
                            f"to {hi:.0%} (95 % interval).")
    with_support = [c for c in per_class if c["support"] > 0]
    unknown = sum(1 for t, _ in pairs if t not in model_classes)
    if unknown:
        warnings.append(f"{unknown} test item(s) belong to classes the model was not trained on; they count as wrong.")
    return {
        "items": len(pairs), "correct": correct, "accuracy": correct / len(pairs) if pairs else 0.0,
        "macroF1": sum(c["f1"] for c in with_support) / len(with_support) if with_support else 0.0,
        "perClass": per_class, "confusion": {"labels": labels, "matrix": matrix}, "warnings": warnings,
    }


def box_iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = float(iw * ih)
    union = float((a[2] - a[0]) * (a[3] - a[1])) + float((b[2] - b[0]) * (b[3] - b[1])) - inter
    return 0.0 if union <= 0 else inter / union


def match_item(truth: list[tuple], found: list[Region], threshold: float) -> list[tuple[int, float, bool, float]]:
    """Greedy matching of one item's found regions to its truth boxes: (class, score, matched, IoU) per region."""
    used = [False] * len(truth)
    out = []
    for p in sorted(found, key=lambda r: -r.score):
        best, best_iou = -1, threshold
        for k, g in enumerate(truth):
            if used[k] or g[0] != p.cls:
                continue
            iou = box_iou((p.x0, p.y0, p.x1, p.y1), g[1:])
            if iou >= best_iou:
                best_iou, best = iou, k
        if best >= 0:
            used[best] = True
        out.append((p.cls, p.score, best >= 0, best_iou if best >= 0 else 0.0))
    return out


def average_precision(found: list[tuple[float, bool]], truth: int) -> float:
    if truth == 0:
        return 0.0
    ordered = sorted(found, key=lambda f: -f[0])
    recall, precision = [0.0], [1.0]
    tp = fp = 0
    for _, ok in ordered:
        if ok:
            tp += 1
        else:
            fp += 1
        recall.append(tp / truth)
        precision.append(tp / (tp + fp))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return sum((recall[i] - recall[i - 1]) * precision[i] for i in range(1, len(recall)))


def box_figures(per_item: list[tuple[list[tuple], list[Region]]], class_names: list[str]) -> dict:
    """mAP50, mAP50-95, precision and recall (at IoU 0.5 and the score threshold) and AP50 per class."""
    k = len(class_names)
    truth_count = [0] * k
    for truth, _ in per_item:
        for g in truth:
            truth_count[g[0]] += 1
    maps = {}
    ap50 = [0.0] * k
    matched50 = found_total = 0
    iou_sum = 0.0
    per_class_found = [0] * k
    per_class_matched = [0] * k
    for thr in IOU_THRESHOLDS:
        found = [[] for _ in range(k)]
        for truth, regions in per_item:
            for cls, score, ok, iou in match_item(truth, regions, thr):
                found[cls].append((score, ok))
                if thr == 0.5:
                    found_total += 1
                    per_class_found[cls] += 1
                    if ok:
                        matched50 += 1
                        per_class_matched[cls] += 1
                        iou_sum += iou
        aps = [average_precision(found[c], truth_count[c]) for c in range(k) if truth_count[c] > 0]
        maps[thr] = sum(aps) / len(aps) if aps else None
        if thr == 0.5:
            ap50 = [average_precision(found[c], truth_count[c]) if truth_count[c] > 0 else None for c in range(k)]
    total_truth = sum(truth_count)
    m5095 = [v for v in maps.values() if v is not None]
    return {
        "map50": maps[0.5],
        "map50_95": sum(m5095) / len(m5095) if len(m5095) == len(IOU_THRESHOLDS) else None,
        "precision": matched50 / found_total if found_total else None,
        "recall": matched50 / total_truth if total_truth else None,
        "perClassAp50": {class_names[c]: ap50[c] for c in range(k)},
        "truthBoxes": total_truth, "foundBoxes": found_total, "matchedBoxes": matched50,
        "meanMatchedIoU": iou_sum / matched50 if matched50 else None,
        "perClass": [{"name": class_names[c], "truth": truth_count[c], "found": per_class_found[c],
                      "matched": per_class_matched[c]} for c in range(k)],
    }


def check_file_names(items: list[DsItem]) -> dict[str, str]:
    """Item id -> 'check/<safe id>.<ext>', unique even when two ids map to the same safe name."""
    names, used = {}, set()
    for it in items:
        stem = safe_file_stem(it.id)
        ext = Path(it.file).suffix.lower() or ".img"
        candidate, n = stem, 2
        while (candidate + ext).lower() in used:
            candidate = f"{stem}_{n}"
            n += 1
        used.add((candidate + ext).lower())
        names[it.id] = f"check/{candidate}{ext}"
    return names


def evaluate(ds: Dataset, task: str, model_path: Path, manifest: dict, onnx_sha256: str, out_dir: Path,
             check=None, log=print) -> tuple[dict, dict | None, dict, list[str]]:
    """Runs the engine on every test item. Writes the test images into out_dir/check/.

    Returns (test figures, box figures or None, check.json, warnings).
    """
    engine = Engine(model_path, manifest)
    class_names = manifest["classNames"]
    items = [i for i in ds.job_items(task) if i.split == "test"]
    files = check_file_names(items)
    (out_dir / "check").mkdir(parents=True, exist_ok=True)
    regions_task = task in ("segment", "detect")
    value_map = value_to_model_class(ds, task) if regions_task else {}
    pairs, per_item, check_items = [], [], []
    uncertain = nothing = errors = 0
    for n, it in enumerate(items):
        if check is not None:
            check()
        shutil.copyfile(it.path, out_dir / files[it.id])
        try:
            image = read_grey(it.path)
            r = engine.infer(image)
        except Exception as exc:  # unreadable image: an error result, never an earlier one
            from .engine import Result

            r = Result(status=STATUS_ERROR, error=f"loading failed: {exc}")
        if r.status == STATUS_UNCERTAIN:
            uncertain += 1
        elif r.status == STATUS_NOTHING:
            nothing += 1
        elif r.status == STATUS_ERROR:
            errors += 1
        pairs.append((it.cls, r.predicted if r.status != STATUS_ERROR else None))
        if regions_task:
            truth = truth_boxes(read_mask(it.mask_path), value_map)
            per_item.append((truth, r.regions if r.status != STATUS_ERROR else []))
        entry = {
            "id": it.id, "file": files[it.id], "status": r.status,
            "predicted": r.predicted if r.predicted is not None else "",
            "confidence": r.confidence, "margin": r.margin,
            "scores": r.scores(class_names) if r.status != STATUS_ERROR else [],
            "regions": [g.to_json() for g in r.regions], "tiles": r.tiles,
        }
        if r.error:
            entry["error"] = r.error
        check_items.append(entry)
        if (n + 1) % 20 == 0 or n + 1 == len(items):
            log(f"evaluation: {n + 1} / {len(items)} test items")

    figures = classification_figures(pairs, class_names, with_none=regions_task)
    warnings = figures.pop("warnings")
    figures["uncertain"] = uncertain + nothing
    figures["nothingFound"] = nothing
    figures["errors"] = errors
    boxes = box_figures(per_item, class_names) if regions_task else None
    if not items:
        warnings.append("No test item: the package carries no test figures and an empty check.")
    if errors:
        warnings.append(f"{errors} test item(s) gave an error in the engine.")
    if regions_task:
        warnings.append("Boxes: a found region counts when it overlaps a truth box of the same class by the IoU "
                        f"threshold or more; only regions above score {manifest['decision']['segScoreThreshold']:.2f} "
                        "count, so mAP is a lower bound of Ultralytics' figure.")
        warnings.append(f"{task.capitalize()}: an item's class is the class of its highest-scoring region.")
    check_doc = {"format": "dys-check-1", "onnxSha256": onnx_sha256, "task": task, "classNames": class_names,
                 "items": check_items}
    return figures, boxes, check_doc, warnings
