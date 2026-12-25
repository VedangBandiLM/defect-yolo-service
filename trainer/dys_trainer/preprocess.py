"""Preprocessing, spec version 1: native-scale overlapping tiles, nothing cut off.

This is the proof of concept's Python mirror of the C# engine's Preprocessor and TilePlanner, unchanged. The C#
engine and this module must produce bit-identical tensors for the same grey image. Keep the arithmetic order
identical when changing either side:
  * tile counts, positions and shrink steps use the same integer/double expressions;
  * the area resize accumulates in float64 in ascending input-index order, rows first, then columns,
    and rounds half up to integer grey;
  * normalisation is float32: (p / divisor - mean) / std, as torchvision ToTensor + Normalize.

Rules (tile mode), for a length L, tile size S and overlap O:
  * tiles along an axis: n = 1 if L <= S, else ceil((L - O) / (S - O));
  * positions p_i = floor(i * (L - S) / (n - 1) + 0.5); a single tile is centred: p = -floor((S - L) / 2);
  * if nx * ny > maxTiles the whole image shrinks in steps s_k = 1 / (1 + 0.05 k) until it fits: long images are
    never truncated;
  * areas outside the image are padded with its lower median grey (padMode median) or padValue.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SPEC_VERSION = 1

DEFAULT_SPEC = {
    "version": 1,
    "mode": "tile",
    "tileSize": 320,
    "overlap": 32,
    "maxTiles": 16,
    "padMode": "median",
    "padValue": 114,
    "resize": "area",
    "channels": 3,
    "divisor": 255.0,
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "tileAggregation": "mean",
}


def spec_for(tile_size: int) -> dict:
    """The default spec with the given tile size."""
    spec = dict(DEFAULT_SPEC)
    spec["mean"] = list(DEFAULT_SPEC["mean"])
    spec["std"] = list(DEFAULT_SPEC["std"])
    spec["tileSize"] = int(tile_size)
    validate(spec)
    return spec


@dataclass
class Tile:
    index: int
    x: int
    y: int
    size: int


@dataclass
class TilePlan:
    source_width: int
    source_height: int
    scaled_width: int
    scaled_height: int
    tile_size: int
    pad_value: int
    mode: str
    tiles: list = field(default_factory=list)

    @property
    def downscaled(self) -> bool:
        return self.scaled_width != self.source_width or self.scaled_height != self.source_height

    @property
    def scale_factor(self) -> float:
        return min(self.scaled_width / self.source_width, self.scaled_height / self.source_height)


def lower_median(pixels: np.ndarray) -> int:
    hist = np.bincount(pixels.ravel(), minlength=256)
    rank = (pixels.size - 1) // 2
    cumulative = np.cumsum(hist)
    return int(np.searchsorted(cumulative, rank, side="right"))


def count_along(length: int, size: int, overlap: int) -> int:
    if length <= size:
        return 1
    step = size - overlap
    return (length - overlap + step - 1) // step


def positions(length: int, size: int, n: int) -> list[int]:
    if n == 1:
        return [-((size - length) // 2) if length <= size else 0]
    return [int(math.floor((i * (length - size)) / (n - 1) + 0.5)) for i in range(n)]


def scaled_length(length: int, k: int) -> int:
    s = 1.0 / (1.0 + 0.05 * k)
    return max(1, int(math.floor(length * s + 0.5)))


def validate(spec: dict) -> None:
    """The same checks as the C# PreprocessSpec.Validate."""
    if spec.get("version") != SPEC_VERSION:
        raise ValueError(f"preprocessing spec version {spec.get('version')} is not {SPEC_VERSION}")
    if spec["mode"] not in ("tile", "letterbox"):
        raise ValueError("unknown preprocessing mode " + str(spec["mode"]))
    size = spec["tileSize"]
    if not isinstance(size, int) or size < 32 or size > 2048 or size % 32 != 0:
        raise ValueError("tile size must be a multiple of 32 between 32 and 2048")
    if spec["overlap"] < 0 or spec["overlap"] >= size // 2:
        raise ValueError("overlap must be at least 0 and less than half the tile size")
    if spec["maxTiles"] < 1 or spec["maxTiles"] > 256:
        raise ValueError("maxTiles must be between 1 and 256")
    if spec["padMode"] not in ("median", "constant"):
        raise ValueError("unknown pad mode " + str(spec["padMode"]))
    if not 0 <= spec["padValue"] <= 255:
        raise ValueError("pad value must be 0..255")
    if spec["resize"] != "area":
        raise ValueError("only the area resize is implemented")
    if spec["channels"] not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    if len(spec["mean"]) != spec["channels"] or len(spec["std"]) != spec["channels"]:
        raise ValueError("mean and std need one value per channel")
    if any(s == 0 for s in spec["std"]):
        raise ValueError("std must not be 0")
    if not spec["divisor"] > 0:
        raise ValueError("divisor must be positive")
    if spec["tileAggregation"] not in ("mean", "max"):
        raise ValueError("tile aggregation must be mean or max")


def plan_tiles(width: int, height: int, spec: dict, pad_value: int) -> TilePlan:
    validate(spec)
    size = spec["tileSize"]
    if spec["mode"] == "letterbox":
        s = min(1.0, min(size / width, size / height))
        sw = min(size, max(1, int(math.floor(width * s + 0.5))))
        sh = min(size, max(1, int(math.floor(height * s + 0.5))))
        nx = ny = 1
    else:
        k = 0
        while True:
            sw, sh = scaled_length(width, k), scaled_length(height, k)
            if count_along(sw, size, spec["overlap"]) * count_along(sh, size, spec["overlap"]) <= spec["maxTiles"]:
                break
            k += 1
            if k > 100000:
                raise ValueError(f"no tiling found for {width}x{height}")
        nx, ny = count_along(sw, size, spec["overlap"]), count_along(sh, size, spec["overlap"])
    plan = TilePlan(width, height, sw, sh, size, pad_value, spec["mode"])
    index = 0
    for y in positions(sh, size, ny):
        for x in positions(sw, size, nx):
            plan.tiles.append(Tile(index, x, y, size))
            index += 1
    return plan


def _weights(n: int, m: int):
    result = []
    for o in range(m):
        start = (o * n) / m
        end = ((o + 1) * n) / m
        i0 = math.floor(start)
        i1 = min(n, math.ceil(end))
        idx, wt = [], []
        for i in range(i0, i1):
            cover = min(end, i + 1) - max(start, i)
            if cover <= 0:
                continue
            idx.append(i)
            wt.append(cover * m / n)
        result.append((idx, wt))
    return result


def area_resize(src: np.ndarray, ow: int, oh: int) -> np.ndarray:
    """Box average with exact pixel coverage; rows first (float64), then columns, then round half up."""
    h, w = src.shape
    if ow > w or oh > h or ow < 1 or oh < 1:
        raise ValueError("area_resize only shrinks")
    s = src.astype(np.float64)
    tmp = np.zeros((h, ow), dtype=np.float64)
    for ox, (idx, wt) in enumerate(_weights(w, ow)):
        acc = np.zeros(h, dtype=np.float64)
        for i, wgt in zip(idx, wt):
            acc += wgt * s[:, i]
        tmp[:, ox] = acc
    dst = np.zeros((oh, ow), dtype=np.uint8)
    for oy, (idx, wt) in enumerate(_weights(h, oh)):
        acc = np.zeros(ow, dtype=np.float64)
        for i, wgt in zip(idx, wt):
            acc += wgt * tmp[i, :]
        dst[oy, :] = np.clip(np.floor(acc + 0.5), 0, 255).astype(np.uint8)
    return dst


def pad_value_for(image: np.ndarray, spec: dict) -> int:
    return lower_median(image) if spec["padMode"] == "median" else int(spec["padValue"])


def plan_for(image: np.ndarray, spec: dict) -> TilePlan:
    return plan_tiles(image.shape[1], image.shape[0], spec, pad_value_for(image, spec))


def scaled_pixels(image: np.ndarray, plan: TilePlan) -> np.ndarray:
    return area_resize(image, plan.scaled_width, plan.scaled_height) if plan.downscaled else image


def tile_pixels(scaled: np.ndarray, plan: TilePlan, tile: Tile) -> np.ndarray:
    size = tile.size
    out = np.full((size, size), plan.pad_value, dtype=np.uint8)
    sh, sw = scaled.shape
    x0, y0 = max(0, tile.x), max(0, tile.y)
    x1, y1 = min(sw, tile.x + size), min(sh, tile.y + size)
    if x1 > x0 and y1 > y0:
        out[y0 - tile.y: y1 - tile.y, x0 - tile.x: x1 - tile.x] = scaled[y0:y1, x0:x1]
    return out


def prepare(image: np.ndarray, spec: dict):
    """Grey uint8 HxW -> (tensor float32 [tiles, channels, S, S], plan, tiles uint8 [tiles, S, S])."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("expects a 2-D uint8 grey image")
    plan = plan_for(image, spec)
    scaled = scaled_pixels(image, plan)
    tiles = np.stack([tile_pixels(scaled, plan, t) for t in plan.tiles])
    channels = spec["channels"]
    divisor = np.float32(spec["divisor"])
    tensor = np.empty((len(plan.tiles), channels, plan.tile_size, plan.tile_size), dtype=np.float32)
    x = tiles.astype(np.float32) / divisor
    for c in range(channels):
        tensor[:, c] = (x - np.float32(spec["mean"][c])) / np.float32(spec["std"][c])
    return tensor, plan, tiles
