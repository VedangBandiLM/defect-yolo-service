"""ONNX export and manifest.json (the proof of concept's manifest, schema 1, plus the package block).

The manifest records what the inference engine needs to refuse a mismatched model: task, ordered class names, input
and output names and shapes, whether the classification output is already a probability, the segmentation or
detection output layout, the preprocessing spec, the model's SHA-256, package versions and the dataset split.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from . import __version__
from .common import package_versions, sha256_file, utc_now

DECISION = {"minConfidence": 0.5, "minMargin": 0.1, "segScoreThreshold": 0.25, "segNmsIou": 0.7,
            "segMaskThreshold": 0.5}


def _shape(dims) -> list[int]:
    return [d if isinstance(d, int) and d > 0 else -1 for d in dims]


def export_onnx(weights: Path, tile_size: int, target: Path) -> tuple[Path, list[str]]:
    """Exports a checkpoint to ONNX exactly as the proof of concept: dynamic batch, simplified, float32, on the CPU.

    Returns the ONNX path and the checkpoint's class names in model index order.
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = [model.names[i] for i in range(len(model.names))]
    onnx_file = Path(model.export(format="onnx", imgsz=int(tile_size), dynamic=True, simplify=True, half=False,
                                  device="cpu"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx_file, target)
    return target, names


def describe_model(model_path: Path, task: str, class_names: list[str], tile_size: int) -> dict:
    """The manifest's model block, from the ONNX file and a probe run."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(model_path))
    opset = max((o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")), default=0)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = [{"name": i.name, "shape": _shape(i.shape), "type": "float32"} for i in sess.get_inputs()]
    outputs = [{"name": o.name, "shape": _shape(o.shape), "type": "float32"} for o in sess.get_outputs()]
    if len(inputs) != 1:
        raise ValueError("the exported model has more than one input")
    rng = np.random.default_rng(0)
    probe = rng.random((2, 3, tile_size, tile_size), dtype=np.float32)
    result = sess.run(None, {inputs[0]["name"]: probe})
    info = {
        "file": "model.onnx", "sha256": sha256_file(model_path), "sizeBytes": model_path.stat().st_size,
        "opset": int(opset), "inputs": inputs, "outputs": outputs, "outputIsProbability": False,
        "segFormat": None, "maskChannels": 0, "detFormat": None,
    }
    nc = len(class_names)
    if task == "classify":
        out = result[0]
        if out.shape != (2, nc):
            raise ValueError(f"classification output {out.shape} does not have {nc} columns")
        info["outputIsProbability"] = bool(np.allclose(out.sum(axis=1), 1.0, atol=1e-4) and out.min() >= 0)
    elif task == "detect":
        det = result[0]
        if det.ndim == 3 and det.shape[1] == 4 + nc:
            info["detFormat"] = "raw"
        elif det.ndim == 3 and det.shape[2] == 6:
            info["detFormat"] = "end2end"
        else:
            raise ValueError(f"unrecognised detection output {det.shape} for {nc} classes")
    else:
        det, protos = result[0], result[1]
        nm = int(protos.shape[1])
        info["maskChannels"] = nm
        if det.ndim == 3 and det.shape[1] == 4 + nc + nm:
            info["segFormat"] = "raw"
        elif det.ndim == 3 and det.shape[2] == 6 + nm:
            info["segFormat"] = "end2end"
        else:
            raise ValueError(f"unrecognised segmentation output {det.shape} with {nm} prototypes and {nc} classes")
    return info


def build_manifest(*, name: str, task: str, base_model: str, class_names: list[str], model_info: dict,
                   preprocess: dict, dataset: dict, training: dict, package: dict, notes: str | None) -> dict:
    versions = package_versions(with_torch_build=True)
    pkg = dict(package)
    pkg["trainer"] = {"version": __version__, "python": versions.get("python"),
                      "ultralytics": versions.get("ultralytics"), "torch": versions.get("torch")}
    return {
        "schemaVersion": 1,
        "name": name,
        "task": task,
        "purpose": "trained",
        "architecture": Path(base_model).name,
        "classNames": list(class_names),
        "model": model_info,
        "preprocess": preprocess,
        "decision": dict(DECISION),
        "dataset": dataset,
        "training": training,
        "packages": versions,
        "createdUtc": utc_now(),
        "notes": notes,
        "package": pkg,
    }
