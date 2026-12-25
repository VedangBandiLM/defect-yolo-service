"""Command line: python -m dys_trainer {serve, worker, doctor, samples, probe-device}."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import DEFAULT_HOST, DEFAULT_PORT


def _data_root(value: str | None) -> Path:
    return Path(value or os.environ.get("DYS_DATA_ROOT") or "data").resolve()


def _weights_dir(value: str | None, data_root: Path) -> Path:
    return Path(value or os.environ.get("DYS_WEIGHTS_DIR") or (data_root / "weights")).resolve()


def probe_device_main() -> int:
    """One JSON line: ONNX Runtime and PyTorch import, and the GPU check (common.cuda_usable) on GPU 0."""
    import warnings

    result = {"cudaAvailable": False, "usable": False, "reason": None, "gpu": None, "torch": None, "torchError": None,
              "torchCuda": None, "capability": None, "onnxruntime": None, "onnxruntimeProviders": None,
              "onnxruntimeError": None}
    try:
        import onnxruntime as ort

        result["onnxruntime"] = ort.__version__
        result["onnxruntimeProviders"] = list(ort.get_available_providers())
    except Exception as exc:
        result["onnxruntimeError"] = f"{type(exc).__name__}: {' '.join(str(exc).split())[:300]}"
    try:
        import torch

        from .common import cuda_usable

        result["torch"] = torch.__version__
        result["torchCuda"] = torch.version.cuda
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result["cudaAvailable"] = bool(torch.cuda.is_available()) if torch.version.cuda else False
        usable, reason, detail = cuda_usable(torch, 0)
        result.update(usable=usable, reason=reason, gpu=detail.get("gpu"), torchCuda=detail.get("torchCuda"),
                      capability=detail.get("capability"))
    except Exception as exc:
        message = f"{type(exc).__name__}: {' '.join(str(exc).split())[:300]}"
        if result["torch"] is None:
            result["torchError"] = message
        result["reason"] = f"PyTorch could not be checked: {message}"
    print(json.dumps(result), flush=True)
    return 0


def _log_to_file(path: Path, keep_bytes: int = 10 * 2 ** 20) -> None:
    """Sends stdout and stderr to `path` (appending). A file over 10 MB is first renamed to <name>.1."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.is_file() and path.stat().st_size > keep_bytes:
            os.replace(path, path.with_name(path.name + ".1"))
    except OSError:
        pass
    stream = open(path, "a", encoding="utf-8", buffering=1, errors="replace")
    sys.stdout = stream
    sys.stderr = stream


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass
    p = argparse.ArgumentParser(prog="python -m dys_trainer", description="defect-yolo-service trainer")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="run the HTTP service")
    s.add_argument("--host", default=DEFAULT_HOST, help=f"address to bind (default {DEFAULT_HOST})")
    s.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    s.add_argument("--data-root", help="folder for jobs (default: $DYS_DATA_ROOT or ./data)")
    s.add_argument("--weights-dir", help="folder with the base .pt weights (default: $DYS_WEIGHTS_DIR or "
                                         "<data-root>/weights)")
    s.add_argument("--watchdog-minutes", type=float, default=20.0,
                   help="stop a worker that writes no progress for this long (default 20)")
    s.add_argument("--require-gpu", action="store_true",
                   help="not ready without a usable GPU, and jobs never run on the CPU (also DYS_REQUIRE_GPU=1)")
    s.add_argument("--log-file", help="append the service's log to this file instead of the console")

    w = sub.add_parser("worker", help="run one job (started by the service)")
    w.add_argument("job_dir")

    d = sub.add_parser("doctor", help="check the environment")
    d.add_argument("--full", action="store_true", help="also train a tiny model on generated data")
    d.add_argument("--data-root")
    d.add_argument("--weights-dir")
    d.add_argument("--json", action="store_true", help="print the result as JSON")
    d.add_argument("--report", help="also write the result as JSON to this file")
    d.add_argument("--require-gpu", action="store_true",
                   help="a GPU that PyTorch cannot use is a problem, as for serve --require-gpu (also DYS_REQUIRE_GPU=1)")
    d.add_argument("--device", default="auto", help="device for --full: auto (default), cpu or a GPU index such as 0; "
                                                    "a GPU index never falls back to the CPU")

    g = sub.add_parser("samples", help="write a synthetic sample dataset")
    g.add_argument("out")
    g.add_argument("--per-class", type=int, default=12)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--classes", default="Dot,Line", help="comma-separated class names (Dot, Line, Blot)")
    g.add_argument("--no-masks", action="store_true")

    sub.add_parser("probe-device", help="print the GPU check as JSON")

    a = p.parse_args(argv)
    if a.command == "serve":
        from .server import serve

        from .readiness import require_gpu_from_env

        root = _data_root(a.data_root)
        if a.log_file:
            _log_to_file(Path(a.log_file))
        return serve(a.host, a.port, root, _weights_dir(a.weights_dir, root), a.watchdog_minutes,
                     require_gpu=a.require_gpu or require_gpu_from_env())
    if a.command == "worker":
        from .worker import run_job

        return run_job(Path(a.job_dir))
    if a.command == "doctor":
        from .doctor import run_doctor
        from .readiness import require_gpu_from_env

        root = _data_root(a.data_root)
        if not re.fullmatch(r"auto|cpu|\d{1,2}", a.device):
            p.error("--device must be auto, cpu or a GPU index such as 0")
        return run_doctor(root, _weights_dir(a.weights_dir, root), full=a.full, as_json=a.json,
                          require_gpu=a.require_gpu or require_gpu_from_env(), device=a.device,
                          report=Path(a.report) if a.report else None)
    if a.command == "samples":
        from .samples import generate_dataset

        info = generate_dataset(a.out, per_class=a.per_class, seed=a.seed,
                                classes=tuple(c.strip() for c in a.classes.split(",") if c.strip()),
                                masks=not a.no_masks)
        print(json.dumps({"path": str(Path(info["path"]).resolve()), "sha256": info["sha256"],
                          "items": len(info["doc"]["items"])}, indent=2))
        return 0
    if a.command == "probe-device":
        return probe_device_main()
    return 2


if __name__ == "__main__":
    sys.exit(main())
