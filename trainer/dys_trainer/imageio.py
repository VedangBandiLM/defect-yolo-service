"""Reading dataset images (8-bit grey) and masks.

Images: PNG, JPEG or BMP, 8-bit grey or colour. Colour is converted to grey with the ITU-R BT.601 weights in fixed
point, (4899 R + 9617 G + 1868 B + 8192) >> 14, the same as the C# engine's host and OpenCV's COLOR_BGR2GRAY.
A pixel with R = G = B keeps its value. 16-bit samples keep their high byte. Alpha is ignored.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def to_grey(img: np.ndarray, name: str = "image") -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise ValueError(f"{name}: unsupported sample type {img.dtype}")
    if img.ndim == 2:
        return np.ascontiguousarray(img)
    if img.ndim == 3 and img.shape[2] in (3, 4):
        b = img[:, :, 0].astype(np.int32)
        g = img[:, :, 1].astype(np.int32)
        r = img[:, :, 2].astype(np.int32)
        return ((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14).astype(np.uint8)
    raise ValueError(f"{name}: unsupported image layout {img.shape}")


def decode_grey(data: bytes, name: str = "image") -> np.ndarray:
    import cv2

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"{name}: not a readable PNG, JPEG or BMP image")
    return to_grey(img, name)


def read_grey(path: Path) -> np.ndarray:
    """An image file as 2-D uint8 grey."""
    path = Path(path)
    return decode_grey(path.read_bytes(), path.name)


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) from the file header."""
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def read_mask(path: Path) -> np.ndarray:
    """A class-index mask: 8-bit single channel (grey or palette indices), as 2-D uint8."""
    from PIL import Image

    path = Path(path)
    with Image.open(path) as im:
        if im.mode not in ("L", "P"):
            raise ValueError(f"{path.name}: a mask must be an 8-bit single-channel PNG, not mode {im.mode}")
        arr = np.array(im)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"{path.name}: a mask must be 8-bit single-channel")
    return arr


def write_png(path: Path, pixels: np.ndarray) -> None:
    """Writes a grey uint8 array as PNG (works with any characters in the path)."""
    import cv2

    ok, buf = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError(f"could not encode {path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
