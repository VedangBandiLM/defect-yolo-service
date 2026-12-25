"""Base models, allowed settings (GET /v1/info) and the validation of POST /v1/jobs."""
from __future__ import annotations

import math
import re
from pathlib import Path

from .common import sha256_file

TASKS = ["classify", "segment", "detect"]

# Official Ultralytics checkpoints, verified to export to ONNX with ultralytics 8.4.251 (n and m sizes; s offered).
BASE_MODELS = {
    "classify": ["yolo26n-cls.pt", "yolo26s-cls.pt", "yolo26m-cls.pt", "yolo11n-cls.pt", "yolo11s-cls.pt"],
    "segment": ["yolo26n-seg.pt", "yolo26s-seg.pt", "yolo26m-seg.pt", "yolo11n-seg.pt", "yolo11s-seg.pt"],
    "detect": ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo11n.pt", "yolo11s.pt"],
}

ALLOWED = {
    "trainingMode": {"allowed": ["quick", "head", "full"], "default": "quick"},
    "epochs": {"min": 1, "max": 300, "default": 40},
    "patience": {"min": 0, "max": 300, "default": 15},
    "batch": {"min": 1, "max": 256, "default": 32},
    "tileSize": {"allowed": [160, 224, 256, 320, 416, 512, 640], "default": 320},
    "seed": {"min": 0, "max": 2147483647, "default": 0},
    "device": {"allowed": ["auto", "cpu", "0", "1", "2", "3", "4", "5", "6", "7"], "default": "auto"},
    "cpuFallback": {"default": True},
    "augment": {"fliplr": 0.5, "flipud": 0.5, "hsv_v": 0.2},
    "watchdogMinutes": {"min": 1, "max": 1440, "default": 20},
}
AUGMENT_KEYS = ("fliplr", "flipud", "hsv_v")
MODEL_NAME = re.compile(r"^[A-Za-z0-9._ -]{1,64}$")


class FieldError(Exception):
    """A request field is wrong: answered as 400 with the field's name in the message."""

    def __init__(self, field: str, message: str, code: str = "invalid_field", status: int = 400):
        self.field = field
        self.code = code
        self.status = status
        super().__init__(f"{field}: {message}")


def size_of(weights: str) -> str | None:
    m = re.match(r"^yolo(?:v?\d+)([nsmlx])(?:-|$)", Path(weights).stem.lower())
    return m.group(1) if m else None


def describe(weights: str) -> str:
    """One line on what a size is for (the proof of concept's BaseModels.Describe)."""
    family = "YOLO26" if weights.lower().startswith("yolo26") else "YOLO11 (older family)" \
        if weights.lower().startswith("yolo11") else "Custom"
    words = {
        "n": "nano: the fastest and smallest; the first choice for live inspection.",
        "s": "small: a balance of speed and accuracy; slower than nano.",
        "m": "medium: more capacity for many or subtle classes; slower than small, so measure the time per tile on "
             "the inspection PC before using it there.",
    }
    return f"{family} {words.get(size_of(weights), 'model.')}"


def base_models(weights_dir: Path) -> dict:
    return {task: [{"name": n, "size": size_of(n), "description": describe(n),
                    "available": (Path(weights_dir) / n).is_file()} for n in names]
            for task, names in BASE_MODELS.items()}


def allowed_settings(default_watchdog: float, require_gpu: bool = False) -> dict:
    out = {k: dict(v) for k, v in ALLOWED.items()}
    out["watchdogMinutes"]["default"] = int(default_watchdog) if float(default_watchdog).is_integer() else default_watchdog
    if require_gpu:
        out["device"]["allowed"] = [d for d in out["device"]["allowed"] if d != "cpu"]
        out["cpuFallback"] = {"default": False, "forced": True}
    return out


def _int(value, field: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            (isinstance(value, float) and (not math.isfinite(value) or value != int(value))):
        raise FieldError(field, "a whole number is needed")
    value = int(value)
    if not lo <= value <= hi:
        raise FieldError(field, f"must be from {lo} to {hi}, not {value}")
    return value


def _number(value, field: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise FieldError(field, "a number is needed")
    if not lo <= value <= hi:
        raise FieldError(field, f"must be from {lo:g} to {hi:g}, not {value:g}")
    return float(value)


def validate_settings(settings, default_watchdog: float = 20) -> dict:
    """Fills in defaults and checks every setting against the allowed ranges. Unknown keys are ignored."""
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise FieldError("settings", "an object is needed")
    out = {}
    mode = settings.get("trainingMode", ALLOWED["trainingMode"]["default"])
    if mode not in ALLOWED["trainingMode"]["allowed"]:
        raise FieldError("settings.trainingMode", f"must be one of {', '.join(ALLOWED['trainingMode']['allowed'])}")
    out["trainingMode"] = mode
    for key in ("epochs", "patience", "batch", "seed"):
        spec = ALLOWED[key]
        out[key] = _int(settings.get(key, spec["default"]), f"settings.{key}", spec["min"], spec["max"])
    tile = settings.get("tileSize", ALLOWED["tileSize"]["default"])
    if isinstance(tile, bool) or tile not in ALLOWED["tileSize"]["allowed"]:
        raise FieldError("settings.tileSize", f"must be one of {', '.join(map(str, ALLOWED['tileSize']['allowed']))}")
    out["tileSize"] = int(tile)
    device = settings.get("device", "auto")
    if isinstance(device, int) and not isinstance(device, bool):
        device = str(device)
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|\d{1,2}", device):
        raise FieldError("settings.device", "must be \"auto\", \"cpu\" or a GPU index such as \"0\"")
    out["device"] = device
    fallback = settings.get("cpuFallback", True)
    if not isinstance(fallback, bool):
        raise FieldError("settings.cpuFallback", "true or false is needed")
    out["cpuFallback"] = fallback
    augment = settings.get("augment", {})
    if augment is None:
        augment = {}
    if not isinstance(augment, dict):
        raise FieldError("settings.augment", "an object is needed")
    out["augment"] = {k: _number(augment.get(k, ALLOWED["augment"][k]), f"settings.augment.{k}", 0.0, 1.0)
                      for k in AUGMENT_KEYS}
    if "watchdogMinutes" in settings and settings["watchdogMinutes"] is not None:
        spec = ALLOWED["watchdogMinutes"]
        out["watchdogMinutes"] = _number(settings["watchdogMinutes"], "settings.watchdogMinutes", spec["min"],
                                         spec["max"])
    return out


def validate_request(body, weights_dir: Path, default_watchdog: float = 20, require_gpu: bool = False) -> dict:
    """Checks a POST /v1/jobs body and returns the normalised request. Raises FieldError naming the field.

    With require_gpu (the service's --require-gpu), device "cpu" is refused, cpuFallback is forced to false and the
    request carries "requireGpu": true, so the worker never trains on the CPU.
    """
    if not isinstance(body, dict):
        raise FieldError("body", "a JSON object is needed")
    model = body.get("model")
    if not isinstance(model, str) or not MODEL_NAME.match(model):
        raise FieldError("model", "1 to 64 characters from A-Z, a-z, 0-9, '.', '_', '-' and space are needed")
    task = body.get("task")
    if task not in TASKS:
        raise FieldError("task", f"must be one of {', '.join(TASKS)}")
    base = body.get("baseModel")
    if not isinstance(base, str) or base not in BASE_MODELS[task]:
        raise FieldError("baseModel", f"must be one of {', '.join(BASE_MODELS[task])} for {task}")
    if not (Path(weights_dir) / base).is_file():
        raise FieldError("baseModel", f"the weights {base} are not in the weights folder; the service never downloads "
                                      "anything, so put the file there first", code="weights_missing")
    settings = validate_settings(body.get("settings"), default_watchdog)
    if require_gpu:
        if settings["device"] == "cpu":
            raise FieldError("settings.device", "this service requires a GPU (--require-gpu), so \"cpu\" is not "
                                                "allowed; use \"auto\" or a GPU index", code="gpu_required")
        settings["cpuFallback"] = False
    dataset = body.get("dataset")
    if not isinstance(dataset, dict):
        raise FieldError("dataset", "an object with path and sha256 is needed")
    path = dataset.get("path")
    if not isinstance(path, str) or not path.strip():
        raise FieldError("dataset.path", "a folder path is needed")
    folder = Path(path)
    if not folder.is_absolute():
        raise FieldError("dataset.path", "an absolute folder path is needed")
    if not (folder / "dataset.json").is_file():
        raise FieldError("dataset.path", "no dataset.json in that folder", code="dataset_missing")
    sha = dataset.get("sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise FieldError("dataset.sha256", "the SHA-256 of dataset.json as 64 hex digits is needed")
    actual = sha256_file(folder / "dataset.json")
    if actual != sha.lower():
        raise FieldError("dataset.sha256", f"does not match dataset.json (its SHA-256 is {actual})",
                         code="dataset_changed")
    requested_by = body.get("requestedBy")
    if requested_by is not None and (not isinstance(requested_by, str) or len(requested_by) > 200):
        raise FieldError("requestedBy", "a string of at most 200 characters is needed")
    out = {"model": model, "task": task, "baseModel": base, "settings": settings,
           "dataset": {"path": str(folder), "sha256": sha.lower()}, "requestedBy": requested_by}
    if require_gpu:
        out["requireGpu"] = True
    return out
