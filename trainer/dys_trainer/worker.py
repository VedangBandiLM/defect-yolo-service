"""One job in its own process: python -m dys_trainer worker <jobDir>.

checking (dataset files and settings) -> training -> exporting -> evaluating -> done, or failed / cancelled.
The service starts it at below-normal priority with its output going to <jobDir>/log.txt, and sets
DYS_WEIGHTS_DIR. The worker owns state.json while it runs and deletes work/ when it ends.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

from .common import read_json, setup_worker_environment, sha256_file, utc_now, write_json
from .control import Cancelled, Control, Reporter
from .dataset import Dataset, DatasetError, load_dataset

TERMINAL = ("done", "failed", "cancelled")


def weights_dir_from_env(data_root: Path) -> Path:
    return Path(os.environ.get("DYS_WEIGHTS_DIR") or (data_root / "weights"))


def remove_tree(path: Path, attempts: int = 10) -> None:
    for _ in range(attempts):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except OSError:
            time.sleep(0.5)
    shutil.rmtree(path, ignore_errors=True)


def write_package(staging: Path, target: Path) -> None:
    """package.zip with manifest.json, model.onnx, report.json, check.json and check/ at its root."""
    tmp = target.with_name(target.name + ".tmp")
    first = ["manifest.json", "model.onnx", "report.json", "check.json"]
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in first:
            zf.write(staging / name, name)
        check = staging / "check"
        for f in sorted(check.iterdir(), key=lambda p: p.name) if check.exists() else []:
            zf.write(f, "check/" + f.name)
    os.replace(tmp, target)


def run_job(job_dir: Path) -> int:
    job_dir = Path(job_dir).resolve()
    data_root = job_dir.parent.parent
    reporter = Reporter(job_dir)
    control = Control(job_dir, data_root, reporter)
    work = job_dir / "work"
    log = reporter.log
    try:
        request = read_json(job_dir / "request.json")
        task = request["task"]
        settings = request["settings"]
        reporter.update(event="state", state="checking", startedUtc=utc_now(), progress=0.0, error=None)
        log(f"job {job_dir.name}: {task}, base model {request['baseModel']}, dataset {request['dataset']['path']}")
        setup_worker_environment(data_root)
        weights = weights_dir_from_env(data_root) / request["baseModel"]
        if not weights.is_file():
            raise FileNotFoundError(f"base weights {request['baseModel']} are not in the weights folder; the service "
                                    "never downloads anything while a job runs")
        ds = load_dataset(Path(request["dataset"]["path"]), expected_sha256=request["dataset"]["sha256"], task=task)
        items = ds.job_items(task)
        counts = Dataset.counts(items)
        log(f"dataset {ds.name} v{ds.version}: {len(items)} items for {task} (train {counts['train']}, "
            f"val {counts['val']}, test {counts['test']}); every file's SHA-256 checked")
        reporter.update(event="dataset", splits=counts)
        control.check()

        from .preprocess import spec_for
        from . import trainset

        spec = spec_for(int(settings["tileSize"]))
        summary = trainset.build(ds, task, spec, work, check=control.check, log=log)
        log(f"training set: tiles {summary['tiles']}, labels {summary['labels']}")
        reporter.event("training_set", tiles=summary["tiles"], labels=summary["labels"])
        warnings = list(ds.warnings) + list(summary["warnings"])
        control.check()

        import torch

        from .common import cuda_usable
        from .train import resolve_device, run as train_run

        require_gpu = bool(request.get("requireGpu"))
        device, label, fallback, detail = resolve_device(settings["device"], bool(settings["cpuFallback"]),
                                                         lambda i: cuda_usable(torch, i), require_gpu=require_gpu)
        log(f"device {label} (requested {settings['device']}" + (", GPU required" if require_gpu else "") + ")"
            + (f"; fallback: {fallback}" if fallback else ""))
        reporter.update(event="device", data={"detail": detail}, device=label, deviceRequested=settings["device"],
                        deviceFallback=fallback)
        reporter.update(event="state", state="training", progress=0.05)
        workers = int(os.environ.get("DYS_DATALOADER_WORKERS", "2"))
        tr = train_run(task=task, weights=weights, data=summary["data"], settings=settings, device=device,
                       work_dir=work, control=control, reporter=reporter, workers=workers)
        control.check()

        reporter.update(event="state", state="exporting", progress=0.9)
        from .export import build_manifest, describe_model, export_onnx

        staging = work / "package"
        staging.mkdir(parents=True, exist_ok=True)
        model_path, names = export_onnx(tr["best"], spec["tileSize"], staging / "model.onnx")
        if names != summary["classFolders"]:
            raise ValueError(f"the trained model's classes {names} are not the dataset's {summary['classFolders']}")
        class_names = summary["classes"]
        model_info = describe_model(model_path, task, class_names, spec["tileSize"])
        manifest = build_manifest(
            name=request["model"], task=task, base_model=request["baseModel"], class_names=class_names,
            model_info=model_info, preprocess=spec,
            dataset={"projectName": ds.name, "exportId": job_dir.name, "splitId": Dataset.split_id(items),
                     "itemsPerSplit": counts, "tilesPerSplit": summary["tiles"]},
            training={"runId": job_dir.name, "epochs": int(settings["epochs"]), "epochsCompleted": tr["epochsRun"],
                      "imageSize": spec["tileSize"], "batch": int(settings["batch"]), "device": label,
                      "deviceRequested": settings["device"], "deviceFallback": fallback,
                      "seed": int(settings["seed"]), "frozenLayers": tr["frozenLayers"],
                      "finalValMetrics": tr["finalValMetrics"]},
            package={"format": "dys-package-1", "jobId": job_dir.name, "model": request["model"],
                     "datasetName": ds.name, "datasetVersion": ds.version, "datasetSha256": ds.json_sha256,
                     "baseModel": request["baseModel"], "settings": settings},
            notes=("No validation item: validation used the training tiles." if summary.get("valIsTrain") else None),
        )
        write_json(staging / "manifest.json", manifest)
        control.check()

        reporter.update(event="state", state="evaluating", progress=0.95)
        from .evaluate import evaluate

        figures, boxes, check_doc, ev_warnings = evaluate(ds, task, model_path, manifest, model_info["sha256"],
                                                          staging, check=control.check, log=log)
        report = {
            "format": "dys-report-1", "task": task, "classNames": class_names, "splits": counts,
            "skipped": ds.skipped, "test": figures, "boxes": boxes,
            "val": {"bestEpoch": tr["bestEpoch"], "metrics": tr["valMetrics"]},
            "training": {"epochsRun": tr["epochsRun"], "bestEpoch": tr["bestEpoch"], "seconds": tr["seconds"],
                         "device": label, "deviceFallback": fallback, "frozenLayers": tr["frozenLayers"],
                         "pausedSeconds": tr["pausedSeconds"], "tiles": summary["tiles"]},
            "warnings": warnings + ev_warnings,
        }
        write_json(staging / "report.json", report)
        write_json(staging / "check.json", check_doc)
        control.check()
        write_package(staging, job_dir / "package.zip")
        log(f"package written: {sha256_file(job_dir / 'package.zip')[:12]}..., test accuracy "
            f"{figures['accuracy']:.3f} on {figures['items']} items")
        reporter.update(event="state", state="done", progress=1.0, finishedUtc=utc_now(), paused=False,
                        pauseReason=None)
        return 0
    except Cancelled:
        log("cancelled: stopped after the current batch; no package")
        reporter.update(event="state", state="cancelled", finishedUtc=utc_now(), paused=False, pauseReason=None)
        return 0
    except DatasetError as exc:
        log(f"failed: {exc}")
        reporter.update(event="state", state="failed", finishedUtc=utc_now(), error=str(exc), paused=False)
        return 1
    except Exception as exc:
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        log(f"failed: {message}")
        reporter.update(event="state", state="failed", finishedUtc=utc_now(), error=message, paused=False)
        return 1
    finally:
        remove_tree(work)
        sys.stdout.flush()
