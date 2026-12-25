"""Command line: python -m dys_trainer {serve, worker, doctor, samples, probe-device}."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import DEFAULT_HOST, DEFAULT_PORT


def _data_root(value: str | None) -> Path:
    return Path(value or os.environ.get("DYS_DATA_ROOT") or "data").resolve()


def _weights_dir(value: str | None, data_root: Path) -> Path:
    return Path(value or os.environ.get("DYS_WEIGHTS_DIR") or (data_root / "weights")).resolve()


def probe_device_main() -> int:
    import warnings

    result = {"cudaAvailable": False, "usable": False, "reason": None, "gpu": None}
    try:
        import torch

        from .common import cuda_usable

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result["cudaAvailable"] = bool(torch.cuda.is_available()) if torch.version.cuda else False
        usable, reason, detail = cuda_usable(torch, 0)
        result.update(usable=usable, reason=reason, gpu=detail.get("gpu"), torchCuda=detail.get("torchCuda"),
                      capability=detail.get("capability"))
    except Exception as exc:
        result["reason"] = f"PyTorch could not be checked: {type(exc).__name__}: {exc}"
    print(json.dumps(result), flush=True)
    return 0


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

    w = sub.add_parser("worker", help="run one job (started by the service)")
    w.add_argument("job_dir")

    d = sub.add_parser("doctor", help="check the environment")
    d.add_argument("--full", action="store_true", help="also train a tiny model on generated data")
    d.add_argument("--data-root")
    d.add_argument("--weights-dir")
    d.add_argument("--json", action="store_true", help="print the result as JSON")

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

        root = _data_root(a.data_root)
        return serve(a.host, a.port, root, _weights_dir(a.weights_dir, root), a.watchdog_minutes)
    if a.command == "worker":
        from .worker import run_job

        return run_job(Path(a.job_dir))
    if a.command == "doctor":
        from .doctor import run_doctor

        root = _data_root(a.data_root)
        return run_doctor(root, _weights_dir(a.weights_dir, root), full=a.full, as_json=a.json)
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
