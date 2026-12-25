"""A Python mirror of the inference engine (the proof of concept's C# DefectInferenceEngine and its decoders).

The trainer uses it to score the exported ONNX model on the test items and to write check.json, which the inference
service re-runs and compares (same class, confidence within 0.001, boxes within 1 px). So the steps and their
arithmetic follow the C# code closely:

  * preprocessing: preprocess.prepare (bit-identical tensors);
  * ONNX Runtime on CPU with the same session options (all graph optimisations, sequential, 2 intra-op threads);
  * classify: tile probabilities in double, softmax unless the graph already ends in one, mean (or max) over tiles,
    top class with the lowest index on ties, margin, uncertain below minConfidence or minMargin;
  * segment and detect: per tile, score > threshold, class-aware greedy NMS in float32 (classes offset by 7680),
    masks from prototypes (crop to the box, bilinear upsampling with align_corners = false, logit threshold), then
    one instance or box for a defect seen in several tiles (overlap > 30 % of the smaller one), mapped back to the
    original image; the best instance decides, uncertain below minConfidence.

float32 values are kept as numpy float32 where C# uses float, and Python floats where C# uses double.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .preprocess import prepare

F32 = np.float32
MAX_CANDIDATES = 30000
MAX_DETECTIONS_PER_TILE = 300
CLASS_OFFSET = F32(7680.0)  # Ultralytics max_wh: separates classes for class-aware NMS
TOP_K = 5

STATUS_OK = "ok"
STATUS_UNCERTAIN = "uncertain"
STATUS_NOTHING = "nothing_found"
STATUS_ERROR = "error"


@dataclass
class Candidate:
    tile: int
    cls: int
    score: np.float32
    x1: np.float32
    y1: np.float32
    x2: np.float32
    y2: np.float32
    coefs: np.ndarray | None = None


@dataclass
class Region:
    """One instance or box in original image pixels."""
    cls: int
    name: str
    score: float
    x0: int
    y0: int
    x1: int
    y1: int
    area: int

    def to_json(self) -> dict:
        return {"class": self.name, "classIndex": self.cls, "score": self.score,
                "box": [float(self.x0), float(self.y0), float(self.x1), float(self.y1)], "areaPixels": self.area}


@dataclass
class Result:
    status: str = STATUS_ERROR
    predicted_index: int = -1
    predicted: str | None = None
    confidence: float = 0.0
    margin: float = 0.0
    probabilities: list | None = None
    regions: list = field(default_factory=list)
    tiles: int = 0
    error: str | None = None
    uncertain_reason: str | None = None
    timings: dict = field(default_factory=dict)

    def scores(self, class_names: list[str]) -> list[float]:
        """classify: the class probabilities; segment and detect: each class's best region score, 0 when none."""
        if self.probabilities is not None:
            return [float(p) for p in self.probabilities]
        best = [0.0] * len(class_names)
        for r in self.regions:
            best[r.cls] = max(best[r.cls], r.score)
        return best


# ---------------------------------------------------------------- classification


def tile_probabilities(output: np.ndarray, tiles: int, classes: int, is_probability: bool) -> list[list[float]]:
    flat = np.asarray(output, dtype=np.float32).reshape(-1)
    if flat.size != tiles * classes:
        raise ValueError(f"classification output has {flat.size} values; expected {tiles} x {classes}")
    rows = []
    for t in range(tiles):
        row = [float(v) for v in flat[t * classes:(t + 1) * classes]]
        if not is_probability:
            softmax(row)
        for v in row:
            if math.isnan(v) or math.isinf(v):
                raise ValueError("the model returned NaN or infinity")
        rows.append(row)
    return rows


def softmax(row: list[float]) -> None:
    m = max(row)
    s = 0.0
    for i in range(len(row)):
        row[i] = math.exp(row[i] - m)
        s += row[i]
    for i in range(len(row)):
        row[i] /= s


def aggregate(tile_probs: list[list[float]], aggregation: str) -> list[float]:
    classes = len(tile_probs[0])
    agg = [0.0] * classes
    if aggregation == "max":
        for c in range(classes):
            agg[c] = max(p[c] for p in tile_probs)
        s = 0.0
        for v in agg:
            s += v
        if s > 0:
            for c in range(classes):
                agg[c] /= s
    else:
        for p in tile_probs:
            for c in range(classes):
                agg[c] += p[c]
        for c in range(classes):
            agg[c] /= len(tile_probs)
    return agg


def decode_classification(output: np.ndarray, manifest: dict, plan, result: Result) -> None:
    names = manifest["classNames"]
    classes = len(names)
    tile_probs = tile_probabilities(output, len(plan.tiles), classes, bool(manifest["model"]["outputIsProbability"]))
    probs = aggregate(tile_probs, manifest["preprocess"]["tileAggregation"])
    order = sorted(range(classes), key=lambda c: (-probs[c], c))
    top = order[0]
    result.predicted_index = top
    result.predicted = names[top]
    result.confidence = probs[top]
    result.margin = probs[top] - probs[order[1]] if classes > 1 else probs[top]
    result.probabilities = probs
    d = manifest["decision"]
    uncertain = result.confidence < d["minConfidence"] or (classes > 1 and result.margin < d["minMargin"])
    result.status = STATUS_UNCERTAIN if uncertain else STATUS_OK
    if uncertain:
        result.uncertain_reason = (f"confidence {result.confidence:.3f} < {d['minConfidence']:.2f}"
                                   if result.confidence < d["minConfidence"]
                                   else f"margin {result.margin:.3f} < {d['minMargin']:.2f}")


# ---------------------------------------------------------------- boxes and NMS


def iou_one_to_many(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of box a against boxes b, in float32 with the C# operation order."""
    iw = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
    ih = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = inter / union
    iou = np.where((iw <= 0) | (ih <= 0) | (union <= 0), F32(0), iou).astype(F32)
    return iou


def nms_indices(boxes: np.ndarray, classes: np.ndarray, scores: np.ndarray, iou_thr: np.float32,
                max_keep: int) -> list[int]:
    """Greedy class-aware NMS on score-sorted candidates (boxes offset per class, as Ultralytics does)."""
    n = len(scores)
    if n == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    offset = classes.astype(F32) * CLASS_OFFSET
    shifted = (boxes.astype(F32) + offset[:, None]).astype(F32)
    suppressed = np.zeros(n, dtype=bool)
    keep: list[int] = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        if len(keep) >= max_keep:
            break
        over = iou_one_to_many(shifted[i], shifted) > iou_thr
        over[i] = False
        suppressed |= over
    return keep


def from_raw(det: np.ndarray, t: int, classes: int, nm: int, score_thr: np.float32,
             iou_thr: np.float32) -> list[Candidate]:
    """Raw layout [tiles, 4 + classes + nm, anchors]: cx, cy, w, h, class scores, mask coefficients."""
    rows, anchors = det.shape[1], det.shape[2]
    if rows != 4 + classes + nm:
        raise ValueError(f"detection output has {rows} rows; expected 4 + {classes} classes"
                         + (f" + {nm} mask coefficients" if nm > 0 else ""))
    d = det[t]
    scores = d[4:4 + classes]
    best_c = np.argmax(scores, axis=0)
    best = scores[best_c, np.arange(anchors)]
    idx = np.nonzero(best > score_thr)[0]  # Ultralytics keeps score > conf
    if idx.size == 0:
        return []
    cx, cy, w, h = d[0, idx], d[1, idx], d[2, idx], d[3, idx]
    two = F32(2)
    x1, y1, x2, y2 = cx - w / two, cy - h / two, cx + w / two, cy + h / two
    sc = best[idx]
    cls = best_c[idx]
    coefs = d[4 + classes:4 + classes + nm, idx].T if nm > 0 else None
    order = np.argsort(-sc, kind="stable")[:MAX_CANDIDATES]
    boxes = np.stack([x1, y1, x2, y2], axis=1)[order]
    keep = nms_indices(boxes, cls[order], sc[order], iou_thr, MAX_DETECTIONS_PER_TILE)
    out = []
    for k in keep:
        j = order[k]
        out.append(Candidate(t, int(cls[j]), sc[j], x1[j], y1[j], x2[j], y2[j],
                             np.ascontiguousarray(coefs[j]) if coefs is not None else None))
    return out


def from_end2end(det: np.ndarray, t: int, classes: int, nm: int, score_thr: float) -> list[Candidate]:
    """End-to-end layout [tiles, K, 6 + nm]: x1, y1, x2, y2, score, class, coefficients (already filtered)."""
    k, cols = det.shape[1], det.shape[2]
    if cols != 6 + nm:
        raise ValueError(f"end-to-end output has {cols} columns; expected 6 + {nm}")
    out = []
    for i in range(k):
        row = det[t, i]
        score = row[4]
        cls = int(row[5])  # truncation toward zero, as (int) in C#
        if not (float(score) > score_thr) or cls < 0 or cls >= classes:
            continue
        out.append(Candidate(t, cls, score, row[0], row[1], row[2], row[3],
                             np.ascontiguousarray(row[6:6 + nm]) if nm > 0 else None))
    out.sort(key=lambda c: -float(c.score))
    return out[:MAX_DETECTIONS_PER_TILE]


# ---------------------------------------------------------------- segmentation


@dataclass
class ScaledInstance:
    cls: int
    score: float
    mask: np.ndarray  # bool [scaled height, scaled width]
    area: int
    min_x: int
    min_y: int
    max_x: int
    max_y: int


def mask_for_candidate(c: Candidate, proto: np.ndarray, nm: int, mh: int, mw: int, size: int,
                       mask_logit: np.float32, tile, plan) -> ScaledInstance | None:
    rx, ry = F32(mw) / F32(size), F32(mh) / F32(size)
    bx1, by1, bx2, by2 = c.x1 * rx, c.y1 * ry, c.x2 * rx, c.y2 * ry
    low = np.zeros((mh, mw), dtype=F32)
    ys = np.arange(mh, dtype=F32)
    xs = np.arange(mw, dtype=F32)
    rows = np.nonzero((ys >= by1) & (ys < by2))[0]
    cols = np.nonzero((xs >= bx1) & (xs < bx2))[0]
    if rows.size and cols.size:
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        acc = np.zeros((r1 - r0, c1 - c0), dtype=F32)
        for k in range(nm):
            acc = acc + c.coefs[k] * proto[k, r0:r1, c0:c1]
        low[r0:r1, c0:c1] = acc

    sw, sh = plan.scaled_width, plan.scaled_height
    sx, sy = F32(mw) / F32(size), F32(mh) / F32(size)
    u0, u1 = max(0, int(math.floor(float(c.x1)))), min(size - 1, int(math.ceil(float(c.x2))))
    v0, v1 = max(0, int(math.floor(float(c.y1)))), min(size - 1, int(math.ceil(float(c.y2))))
    if v1 < v0 or u1 < u0:
        return None
    vs = np.arange(v0, v1 + 1)
    us = np.arange(u0, u1 + 1)
    vf, uf = vs.astype(F32), us.astype(F32)
    vs = vs[(vf >= c.y1) & (vf < c.y2) & (tile.y + vs >= 0) & (tile.y + vs < sh)]
    us = us[(uf >= c.x1) & (uf < c.x2) & (tile.x + us >= 0) & (tile.x + us < sw)]
    if vs.size == 0 or us.size == 0:
        return None
    half = F32(0.5)
    src_y = np.maximum(F32(0), sy * (vs.astype(F32) + half) - half).astype(F32)
    y0 = src_y.astype(np.int64)
    y1 = np.where(y0 < mh - 1, y0 + 1, y0)
    ly1 = (src_y - y0.astype(F32)).astype(F32)
    ly0 = (F32(1) - ly1).astype(F32)
    src_x = np.maximum(F32(0), sx * (us.astype(F32) + half) - half).astype(F32)
    x0 = src_x.astype(np.int64)
    x1 = np.where(x0 < mw - 1, x0 + 1, x0)
    lx1 = (src_x - x0.astype(F32)).astype(F32)
    lx0 = (F32(1) - lx1).astype(F32)
    LY0, LY1 = ly0[:, None], ly1[:, None]
    LX0, LX1 = lx0[None, :], lx1[None, :]
    value = LY0 * (LX0 * low[np.ix_(y0, x0)] + LX1 * low[np.ix_(y0, x1)]) \
        + LY1 * (LX0 * low[np.ix_(y1, x0)] + LX1 * low[np.ix_(y1, x1)])
    hit = value > mask_logit
    if not hit.any():
        return None
    mask = np.zeros((sh, sw), dtype=bool)
    hv, hu = np.nonzero(hit)
    cy = tile.y + vs[hv]
    cx = tile.x + us[hu]
    mask[cy, cx] = True
    return ScaledInstance(c.cls, float(c.score), mask, int(hv.size), int(cx.min()), int(cy.min()),
                          int(cx.max()), int(cy.max()))


def merge_instances(items: list[ScaledInstance]) -> list[ScaledInstance]:
    """Same-class instances whose masks overlap by more than 30 % of the smaller one, or touch, are united."""
    result: list[ScaledInstance] = []
    for inst in sorted(items, key=lambda i: -i.score):
        target = None
        for r in result:
            if r.cls != inst.cls:
                continue
            if inst.max_x < r.min_x - 1 or inst.min_x > r.max_x + 1 or inst.max_y < r.min_y - 1 or inst.min_y > r.max_y + 1:
                continue
            x0, x1 = max(inst.min_x, r.min_x), min(inst.max_x, r.max_x)
            y0, y1 = max(inst.min_y, r.min_y), min(inst.max_y, r.max_y)
            inter = 0
            if x1 >= x0 and y1 >= y0:
                inter = int(np.count_nonzero(inst.mask[y0:y1 + 1, x0:x1 + 1] & r.mask[y0:y1 + 1, x0:x1 + 1]))
            if inter > 0.3 * min(inst.area, r.area):
                target = r
                break
        if target is None:
            result.append(inst)
            continue
        ys = slice(inst.min_y, inst.max_y + 1)
        xs = slice(inst.min_x, inst.max_x + 1)
        new = inst.mask[ys, xs] & ~target.mask[ys, xs]
        target.area += int(np.count_nonzero(new))
        target.mask[ys, xs] |= inst.mask[ys, xs]
        target.min_x, target.max_x = min(target.min_x, inst.min_x), max(target.max_x, inst.max_x)
        target.min_y, target.max_y = min(target.min_y, inst.min_y), max(target.max_y, inst.max_y)
        target.score = max(target.score, inst.score)
    return result


def instance_to_original(s: ScaledInstance, plan, names: list[str]) -> Region:
    if not plan.downscaled:
        area, min_x, min_y, max_x, max_y = s.area, s.min_x, s.min_y, s.max_x, s.max_y
    else:
        w, h, sw, sh = plan.source_width, plan.source_height, plan.scaled_width, plan.scaled_height
        map_x = np.minimum(sw - 1, (np.arange(w, dtype=np.int64) * sw) // w)
        map_y = np.minimum(sh - 1, (np.arange(h, dtype=np.int64) * sh) // h)
        full = s.mask[np.ix_(map_y, map_x)]
        area = int(np.count_nonzero(full))
        if area:
            ys, xs = np.nonzero(full)
            min_x, max_x, min_y, max_y = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    if area == 0:
        return Region(s.cls, names[s.cls], s.score, 0, 0, 0, 0, 0)
    return Region(s.cls, names[s.cls], s.score, min_x, min_y, max_x + 1, max_y + 1, area)


def decode_segmentation(outputs: dict, manifest: dict, plan, result: Result) -> None:
    m = manifest["model"]
    det = outputs[m["outputs"][0]["name"]]
    proto = outputs[m["outputs"][1]["name"]]
    names = manifest["classNames"]
    classes = len(names)
    nm, mh, mw = int(proto.shape[1]), int(proto.shape[2]), int(proto.shape[3])
    if m.get("maskChannels", 0) > 0 and nm != m["maskChannels"]:
        raise ValueError(f"prototype output has {nm} channels; manifest says {m['maskChannels']}")
    d = manifest["decision"]
    size = plan.tile_size
    thr = d["segMaskThreshold"]
    mask_logit = F32(math.log(thr / (1 - thr)))
    scaled: list[ScaledInstance] = []
    for t, tile in enumerate(plan.tiles):
        if m.get("segFormat") == "end2end":
            kept = from_end2end(det, t, classes, nm, d["segScoreThreshold"])
        else:
            kept = from_raw(det, t, classes, nm, F32(d["segScoreThreshold"]), F32(d["segNmsIou"]))
        for c in kept:
            inst = mask_for_candidate(c, proto[t], nm, mh, mw, size, mask_logit, tile, plan)
            if inst is not None:
                scaled.append(inst)
    regions = [instance_to_original(s, plan, names) for s in merge_instances(scaled)]
    result.regions = sorted([r for r in regions if r.area > 0], key=lambda r: -r.score)
    decide_regions(result, manifest)


# ---------------------------------------------------------------- detection


@dataclass
class ScaledBox:
    cls: int
    score: float
    x0: float
    y0: float
    x1: float
    y1: float
    tiles: set

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


def merge_boxes(boxes: list[ScaledBox]) -> list[ScaledBox]:
    """Boxes of one class from different tiles overlapping by more than 30 % of the smaller one become one."""
    result: list[ScaledBox] = []
    for b in sorted(boxes, key=lambda x: -x.score):
        target = None
        for r in result:
            if r.cls != b.cls or (r.tiles & b.tiles):
                continue
            iw = min(r.x1, b.x1) - max(r.x0, b.x0)
            ih = min(r.y1, b.y1) - max(r.y0, b.y0)
            if iw <= 0 or ih <= 0:
                continue
            if iw * ih > 0.3 * min(r.area, b.area):
                target = r
                break
        if target is None:
            result.append(b)
            continue
        target.x0, target.y0 = min(target.x0, b.x0), min(target.y0, b.y0)
        target.x1, target.y1 = max(target.x1, b.x1), max(target.y1, b.y1)
        target.score = max(target.score, b.score)
        target.tiles |= b.tiles
    return result


def box_to_original(b: ScaledBox, plan, names: list[str]) -> Region:
    w, h = plan.source_width, plan.source_height
    fx = w / plan.scaled_width if plan.downscaled else 1.0
    fy = h / plan.scaled_height if plan.downscaled else 1.0
    x0, y0 = max(0, int(math.floor(b.x0 * fx))), max(0, int(math.floor(b.y0 * fy)))
    x1, y1 = min(w, int(math.ceil(b.x1 * fx))), min(h, int(math.ceil(b.y1 * fy)))
    area = max(0, x1 - x0) * max(0, y1 - y0)
    return Region(b.cls, names[b.cls], b.score, x0, y0, x1, y1, area)


def decode_detection(outputs: dict, manifest: dict, plan, result: Result) -> None:
    m = manifest["model"]
    det = outputs[m["outputs"][0]["name"]]
    names = manifest["classNames"]
    classes = len(names)
    d = manifest["decision"]
    sw, sh = F32(plan.scaled_width), F32(plan.scaled_height)
    boxes: list[ScaledBox] = []
    for t, tile in enumerate(plan.tiles):
        if m.get("detFormat") == "end2end":
            kept = from_end2end(det, t, classes, 0, d["segScoreThreshold"])
        else:
            kept = from_raw(det, t, classes, 0, F32(d["segScoreThreshold"]), F32(d["segNmsIou"]))
        tx, ty = F32(tile.x), F32(tile.y)
        for c in kept:
            # tile pixels -> image pixels, cut to the image (a tile can reach into the padding); float32 as in C#
            x0 = float(max(F32(0), tx + c.x1))
            y0 = float(max(F32(0), ty + c.y1))
            x1 = float(min(sw, tx + c.x2))
            y1 = float(min(sh, ty + c.y2))
            if x1 - x0 < 0.5 or y1 - y0 < 0.5:
                continue
            boxes.append(ScaledBox(c.cls, float(c.score), x0, y0, x1, y1, {t}))
    regions = [box_to_original(b, plan, names) for b in merge_boxes(boxes)]
    result.regions = sorted([r for r in regions if r.area > 0], key=lambda r: -r.score)
    decide_regions(result, manifest)


def decide_regions(result: Result, manifest: dict) -> None:
    """The item's prediction from its regions (sorted by score): the best one's class, uncertain below minConfidence."""
    d = manifest["decision"]
    if not result.regions:
        result.predicted_index = -1
        result.predicted = None
        result.confidence = 0.0
        result.margin = 0.0
        result.status = STATUS_NOTHING
        result.uncertain_reason = f"no region above score {d['segScoreThreshold']:.2f}"
        return
    top = result.regions[0]
    result.predicted_index = top.cls
    result.predicted = top.name
    result.confidence = top.score
    second = next((r for r in result.regions if r.cls != top.cls), None)
    result.margin = top.score - (second.score if second else 0.0)
    uncertain = top.score < d["minConfidence"]
    result.status = STATUS_UNCERTAIN if uncertain else STATUS_OK
    if uncertain:
        result.uncertain_reason = f"best region score {top.score:.3f} < {d['minConfidence']:.2f}"


# ---------------------------------------------------------------- the engine


class Engine:
    """Loads a package's ONNX model once and answers images, like the C# DefectInferenceEngine."""

    def __init__(self, model_path: Path, manifest: dict, intra_op_threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = intra_op_threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.manifest = manifest
        self.input_name = self.session.get_inputs()[0].name
        dim0 = self.session.get_inputs()[0].shape[0]
        self.dynamic_batch = not (isinstance(dim0, int) and dim0 > 0)
        self.output_names = [o.name for o in self.session.get_outputs()]

    def run(self, tensor: np.ndarray) -> dict:
        if self.dynamic_batch or tensor.shape[0] == 1:
            outs = self.session.run(self.output_names, {self.input_name: tensor})
            return dict(zip(self.output_names, outs))
        parts = [self.session.run(self.output_names, {self.input_name: tensor[t:t + 1]}) for t in range(tensor.shape[0])]
        return {name: np.concatenate([p[k] for p in parts], axis=0) for k, name in enumerate(self.output_names)}

    def infer(self, image: np.ndarray) -> Result:
        """Never raises: a failure gives a result with status error and no class."""
        result = Result()
        stage = "preprocessing"
        t0 = time.perf_counter()
        try:
            tensor, plan, _ = prepare(image, self.manifest["preprocess"])
            result.tiles = len(plan.tiles)
            t1 = time.perf_counter()
            stage = "model run"
            outputs = self.run(tensor)
            t2 = time.perf_counter()
            stage = "postprocessing"
            task = self.manifest["task"]
            if task == "classify":
                decode_classification(outputs[self.manifest["model"]["outputs"][0]["name"]], self.manifest, plan, result)
            elif task == "detect":
                decode_detection(outputs, self.manifest, plan, result)
            else:
                decode_segmentation(outputs, self.manifest, plan, result)
            t3 = time.perf_counter()
            result.timings = {"preprocess": (t1 - t0) * 1000, "run": (t2 - t1) * 1000, "postprocess": (t3 - t2) * 1000}
        except Exception as exc:
            result = Result(status=STATUS_ERROR, error=f"{stage} failed: {type(exc).__name__}: {exc}")
        return result
