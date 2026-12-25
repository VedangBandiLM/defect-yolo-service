"""Shared helpers: JSON files, hashing, UTC times, package versions and the GPU check."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import re
import time
from pathlib import Path

# The packages whose versions influence training and export. The first four are reported in /v1/info.
VERSIONED_PACKAGES = ["ultralytics", "torch", "onnxruntime", "torchvision", "onnx", "onnxslim", "numpy",
                      "opencv-python", "pillow"]


def utc_now() -> str:
    """The current UTC time as ISO 8601 with Z, whole seconds: 2026-12-25T10:15:00Z."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_from_epoch(seconds: float) -> str:
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ordinal_key(text: str) -> bytes:
    """Sort key for ordinal order over UTF-16 code units (.NET StringComparer.Ordinal).

    Big-endian UTF-16 bytes compare exactly like the code units, surrogate pairs included.
    """
    return text.encode("utf-16-be", "surrogatepass")


def json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, Path):
        return o.as_posix()
    return str(o)


def dumps(data, indent: int | None = 2) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False, default=json_default)


def read_json(path: Path, retries: int = 40):
    """Reads a JSON file (UTF-8). Retries briefly while another process replaces the file (Windows sharing rules)."""
    last = None
    for _ in range(retries):
        try:
            with open(path, "rb") as f:
                return json.loads(f.read().decode("utf-8-sig"))
        except FileNotFoundError:
            raise
        except (PermissionError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            last = exc
            time.sleep(0.05)
    raise last


def write_json(path: Path, data, retries: int = 40) -> None:
    """Writes JSON atomically: a temporary file next to it, then a replace (retried while a reader holds the file)."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps(data))
        f.write("\n")
    last = None
    for _ in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last = exc
            time.sleep(0.05)
    try:
        tmp.unlink()
    except OSError:
        pass
    raise last


def append_line(path: Path, data: dict, retries: int = 40) -> None:
    """Appends one JSON line (progress.jsonl)."""
    line = json.dumps(data, ensure_ascii=False, default=json_default) + "\n"
    last = None
    for _ in range(retries):
        try:
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line)
            return
        except PermissionError as exc:
            last = exc
            time.sleep(0.05)
    raise last


def package_versions(with_torch_build: bool = False) -> dict:
    """Versions of the packages that influence training and export, read from the installed metadata."""
    from importlib import metadata

    versions = {"python": platform.python_version()}
    for name in VERSIONED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    if with_torch_build:
        try:
            import torch

            versions["cuda (torch build)"] = torch.version.cuda or "none"
            versions["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "none"
        except Exception:
            pass
    return versions


def cuda_usable(torch, index: int = 0) -> tuple[bool, str | None, dict]:
    """Whether PyTorch can really train on GPU `index`, not only whether it sees one.

    Checks, in order: this PyTorch build has CUDA; torch.cuda.is_available(); the GPU exists; the build carries
    kernels for the GPU's architecture (an sm_ of the same major at or below it, or PTX at or below it); and a small
    matrix product on the GPU gives the right answer. Returns (usable, the reason when not, details for the log).
    """
    import warnings

    detail: dict = {"torchCuda": torch.version.cuda}
    if torch.version.cuda is None:
        return False, "this PyTorch build has no CUDA support (CPU-only build)", detail
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            available = bool(torch.cuda.is_available())
        if caught:
            detail["cudaWarning"] = " ".join(" ".join(str(w.message).split()) for w in caught)[:300]
    except Exception as exc:
        return False, f"the CUDA check failed: {' '.join(str(exc).split())[:200]}", detail
    if not available:
        return False, "torch.cuda.is_available() is False" + (
            f" ({detail['cudaWarning']})" if "cudaWarning" in detail else " (no usable GPU or driver)"), detail
    count = torch.cuda.device_count()
    if index >= count:
        return False, f"GPU {index} does not exist ({count} found)", detail
    name = torch.cuda.get_device_name(index)
    major, minor = torch.cuda.get_device_capability(index)
    archs = list(torch.cuda.get_arch_list() or [])
    detail.update(gpu=name, capability=f"{major}.{minor}", archList=archs)
    cap = major * 10 + minor

    def number(arch: str) -> int:
        m = re.search(r"(\d+)", arch)
        return int(m.group(1)) if m else -1

    runs = any(a.startswith("sm_") and number(a) // 10 == major and number(a) <= cap for a in archs) or \
        any(a.startswith("compute_") and 0 <= number(a) <= cap for a in archs)
    if archs and not runs:
        return False, (f"this PyTorch build has no kernels for {name} (sm_{major}{minor}); "
                       f"it was built for {' '.join(archs)}"), detail
    try:
        x = torch.ones((64, 64), device=f"cuda:{index}")
        total = float((x @ x).sum().item())
        torch.cuda.synchronize(index)
    except Exception as exc:
        return False, f"a test operation on {name} failed: {' '.join(str(exc).split())[:200]}", detail
    if total != 64.0 ** 3:
        return False, f"a test operation on {name} gave a wrong result ({total})", detail
    return True, None, detail


def setup_worker_environment(data_root: Path) -> None:
    """Keeps Ultralytics settings inside the data root, and stops it from going online during a job.

    Call before importing ultralytics.
    """
    config = Path(data_root) / "yolo_config"
    config.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
