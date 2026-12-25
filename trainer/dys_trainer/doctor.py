"""python -m dys_trainer doctor [--full]: checks that this machine can run the trainer.

Checks: the Python version, the installed packages against trainer/requirements.txt, PyTorch and the GPU check
(a CPU-only machine is fine: training falls back to the CPU), ONNX Runtime, the base weights, and that the data root
is writable. --full also trains a tiny classification model on generated data through the worker, end to end.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

OK, WARN, FAIL = "ok", "warn", "FAIL"


def requirement_pins() -> dict:
    path = Path(__file__).resolve().parent.parent / "requirements.txt"
    pins = {}
    if not path.is_file():
        return pins
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line and not line.startswith("-"):
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    return pins


def check_packages() -> list[tuple]:
    from importlib import metadata

    out = []
    for name, want in requirement_pins().items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            out.append((FAIL, f"package {name}", f"not installed (needs {want})"))
            continue
        same = have.split("+")[0] == want.split("+")[0]
        out.append((OK if same else WARN, f"package {name}", have if same else f"{have} installed, {want} pinned"))
    return out


def check_torch() -> list[tuple]:
    try:
        import torch

        from .common import cuda_usable
    except Exception as exc:
        return [(FAIL, "PyTorch", f"cannot be imported: {exc}")]
    usable, reason, detail = cuda_usable(torch, 0)
    build = f"torch {torch.__version__}, CUDA build {torch.version.cuda or 'none'}"
    if usable:
        return [(OK, "PyTorch", build), (OK, "GPU", f"{detail.get('gpu')} (capability {detail.get('capability')}) "
                                                    "passes the check")]
    return [(OK, "PyTorch", build), (WARN, "GPU", f"not usable, training runs on the CPU: {reason}")]


def check_onnxruntime() -> list[tuple]:
    try:
        import onnxruntime as ort
    except Exception as exc:
        return [(FAIL, "ONNX Runtime", f"cannot be imported: {exc}")]
    providers = ort.get_available_providers()
    status = OK if "CPUExecutionProvider" in providers else FAIL
    return [(status, "ONNX Runtime", f"{ort.__version__}, providers {', '.join(providers)}")]


def check_weights(weights_dir: Path) -> list[tuple]:
    from .settings import BASE_MODELS

    out = []
    if not weights_dir.is_dir():
        return [(FAIL, "weights", f"the folder {weights_dir} does not exist")]
    for task, names in BASE_MODELS.items():
        found = [n for n in names if (weights_dir / n).is_file()]
        out.append((OK if found else WARN, f"weights for {task}",
                    ", ".join(found) if found else f"none of {', '.join(names)} in {weights_dir}"))
    return out


def check_data_root(data_root: Path) -> list[tuple]:
    try:
        data_root.mkdir(parents=True, exist_ok=True)
        probe = data_root / f".doctor-{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        free = shutil.disk_usage(data_root).free / 2 ** 30
        return [(OK if free > 2 else WARN, "data root", f"{data_root} is writable, {free:.1f} GB free")]
    except OSError as exc:
        return [(FAIL, "data root", f"{data_root} is not writable: {exc}")]


def full_check(data_root: Path, weights_dir: Path) -> list[tuple]:
    """Trains yolo26n-cls (or yolo11n-cls) for one epoch on generated data through the worker."""
    import zipfile

    from .common import read_json, sha256_bytes, utc_now, write_json
    from .samples import generate_dataset
    from .worker import run_job

    base = next((n for n in ("yolo26n-cls.pt", "yolo11n-cls.pt") if (weights_dir / n).is_file()), None)
    if base is None:
        return [(FAIL, "full check", "needs yolo26n-cls.pt or yolo11n-cls.pt in the weights folder")]
    root = data_root / f"doctor-{os.getpid()}"
    try:
        ds = generate_dataset(root / "dataset", per_class=8, seed=1,
                              split={"rule": "file-hash-1", "testPercent": 25, "valPercent": 15, "minImagesToTest": 2})
        job_dir = root / "jobs" / "doctor"
        job_dir.mkdir(parents=True)
        settings = {"trainingMode": "quick", "epochs": 1, "patience": 0, "batch": 8, "tileSize": 160, "seed": 0,
                    "device": "cpu", "cpuFallback": True, "augment": {"fliplr": 0.5, "flipud": 0.5, "hsv_v": 0.2}}
        write_json(job_dir / "request.json", {"model": "doctor", "task": "classify", "baseModel": base,
                                              "settings": settings,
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
            return [(FAIL, "full check", f"the job ended {state.get('state')}: {state.get('error')}")]
        with zipfile.ZipFile(job_dir / "package.zip") as zf:
            names = set(zf.namelist())
            manifest = json.loads(zf.read("manifest.json"))
            onnx_sha = sha256_bytes(zf.read("model.onnx"))
        missing = {"manifest.json", "model.onnx", "report.json", "check.json"} - names
        if missing or onnx_sha != manifest["model"]["sha256"]:
            return [(FAIL, "full check", f"the package is incomplete or its ONNX checksum differs ({missing})")]
        return [(OK, "full check", f"trained {base} for 1 epoch on {state.get('device')} and packaged it in "
                                   f"{seconds:.0f} s")]
    except Exception as exc:
        return [(FAIL, "full check", f"{type(exc).__name__}: {exc}")]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_doctor(data_root: Path, weights_dir: Path, full: bool = False, as_json: bool = False) -> int:
    from . import __version__

    results = [(OK if sys.version_info[:2] == (3, 11) else WARN, "Python",
                f"{platform.python_version()} ({'as pinned' if sys.version_info[:2] == (3, 11) else 'tested with 3.11'})"),
               (OK, "trainer", __version__)]
    results += check_packages()
    results += check_torch()
    results += check_onnxruntime()
    results += check_weights(weights_dir)
    results += check_data_root(data_root)
    if full:
        results += full_check(data_root, weights_dir)
    failed = any(r[0] == FAIL for r in results)
    if as_json:
        print(json.dumps({"ok": not failed, "checks": [{"status": s, "check": c, "detail": d} for s, c, d in results]},
                         indent=2))
    else:
        for status, check, detail in results:
            print(f"[{status:>4}] {check:22s} {detail}")
        print("RESULT: " + ("problems found" if failed else "ready"))
    return 1 if failed else 0
