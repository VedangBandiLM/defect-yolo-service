"""python -m dys_trainer doctor [--full] [--require-gpu] [--device D]: checks that this machine can run the trainer.

The checks are the service's readiness checks (readiness.collect), so the doctor and GET /v1/health always agree:
the Python version, the installed packages against the lock of the installed PyTorch variant, PyTorch and ONNX
Runtime, the GPU (a problem only with --require-gpu), the base weights and the data root. --full also trains a tiny
classification model on generated data through the worker, end to end, on --device.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .readiness import FAIL, OK, WARN, check, collect

LABELS = {OK: "  ok", WARN: "warn", FAIL: "FAIL"}


def full_check(data_root: Path, weights_dir: Path, device: str = "auto", require_gpu: bool = False) -> list[dict]:
    """Trains yolo26n-cls (or yolo11n-cls) for one epoch on generated data through the worker.

    A GPU index (or auto with require_gpu) never falls back to the CPU: the job fails instead.
    """
    import zipfile

    from .common import read_json, sha256_bytes, utc_now, write_json
    from .samples import generate_dataset
    from .worker import run_job

    base = next((n for n in ("yolo26n-cls.pt", "yolo11n-cls.pt") if (weights_dir / n).is_file()), None)
    if base is None:
        return [check(FAIL, "full check", "needs yolo26n-cls.pt or yolo11n-cls.pt in the weights folder",
                      "weights_missing")]
    root = data_root / f"doctor-{os.getpid()}"
    wants_gpu = device not in ("auto", "cpu") or require_gpu
    try:
        ds = generate_dataset(root / "dataset", per_class=8, seed=1,
                              split={"rule": "file-hash-1", "testPercent": 25, "valPercent": 15, "minImagesToTest": 2})
        job_dir = root / "jobs" / "doctor"
        job_dir.mkdir(parents=True)
        settings = {"trainingMode": "quick", "epochs": 1, "patience": 0, "batch": 8, "tileSize": 160, "seed": 0,
                    "device": device, "cpuFallback": not wants_gpu,
                    "augment": {"fliplr": 0.5, "flipud": 0.5, "hsv_v": 0.2}}
        write_json(job_dir / "request.json", {"model": "doctor", "task": "classify", "baseModel": base,
                                              "settings": settings, "requireGpu": bool(require_gpu),
                                              "dataset": {"path": str(Path(ds["path"]).resolve()),
                                                          "sha256": ds["sha256"]}})
        write_json(job_dir / "state.json", {"id": "doctor", "state": "queued", "createdUtc": utc_now(), "history": []})
        os.environ["DYS_WEIGHTS_DIR"] = str(weights_dir)
        os.environ.setdefault("DYS_DATALOADER_WORKERS", "0")
        started = time.time()
        run_job(job_dir)
        seconds = time.time() - started
        state = read_json(job_dir / "state.json")
        if state.get("state") != "done":
            return [check(FAIL, "full check", f"the training test ended {state.get('state')}: {state.get('error')}",
                          "full_check")]
        with zipfile.ZipFile(job_dir / "package.zip") as zf:
            names = set(zf.namelist())
            manifest = json.loads(zf.read("manifest.json"))
            onnx_sha = sha256_bytes(zf.read("model.onnx"))
        missing = {"manifest.json", "model.onnx", "report.json", "check.json"} - names
        if missing or onnx_sha != manifest["model"]["sha256"]:
            return [check(FAIL, "full check", f"the package is incomplete or its ONNX checksum differs ({missing})",
                          "full_check")]
        used = state.get("device") or "?"
        if wants_gpu and not str(used).startswith("cuda"):
            return [check(FAIL, "full check", f"trained on {used}, not on the GPU: {state.get('deviceFallback')}",
                          "full_check")]
        text = f"trained {base} for 1 epoch on {used} and packaged it in {seconds:.0f} s"
        if device == "auto" and not str(used).startswith("cuda"):
            return [check(WARN, "full check", f"{text}; the GPU was not used: {state.get('deviceFallback')}", "gpu")]
        return [check(OK, "full check", text)]
    except Exception as exc:
        return [check(FAIL, "full check", f"{type(exc).__name__}: {exc}", "full_check")]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_doctor(data_root: Path, weights_dir: Path, full: bool = False, as_json: bool = False,
               require_gpu: bool = False, device: str = "auto", report: Path | None = None) -> int:
    result = collect(data_root, weights_dir, require_gpu=require_gpu)
    checks = list(result["checks"])
    if full:
        if result["ready"]:
            checks += full_check(data_root, weights_dir, device=device, require_gpu=require_gpu)
        else:
            checks.append(check(FAIL, "full check", "skipped: fix the problems above first", "full_check"))
    failed = any(c["status"] == FAIL for c in checks)
    doc = {"ok": not failed, "ready": result["ready"], "requireGpu": result["requireGpu"], "gpu": result["gpu"],
           "problems": result["problems"], "warnings": result["warnings"],
           "checks": [{"status": c["status"], "check": c["check"], "code": c["code"], "detail": c["message"]}
                      for c in checks]}
    if report is not None:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if as_json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        for c in checks:
            print(f"[{LABELS[c['status']]}] {c['check']:22s} {c['message']}")
        print("RESULT: " + ("problems found" if failed else "ready"))
    return 1 if failed else 0
