"""Training with Ultralytics YOLO, ported from the proof of concept's train.py.

Augmentation keeps the native pixel scale of defects in classification (no random resized crop, no RandAugment, no
random erasing, no hue or saturation); brightness via hsv_v and flips. Segment and detect use the proof of
concept's settings (scale 0.2, translate 0.1, mosaic 1.0, no mixup or copy-paste).

Training modes: quick freezes the first layers (8 for classification, as tested in the proof of concept; the
backbone for segment and detect), head freezes everything but the head, full freezes nothing.
"""
from __future__ import annotations

import time
from pathlib import Path

from .control import Control, Reporter


class DeviceError(Exception):
    pass


def resolve_device(requested: str, cpu_fallback: bool, probe,
                   require_gpu: bool = False) -> tuple[str, str, str | None, dict]:
    """(device for Ultralytics, device label for the job, fallback reason or None, probe details).

    `probe(index)` returns (usable, reason, details), as common.cuda_usable.
    auto: GPU 0 when it passes the check, else the CPU. cpu: always the CPU. "N": GPU N; when it fails the check
    the CPU, unless cpu_fallback is false, in which case DeviceError.
    require_gpu (the service's --require-gpu): never the CPU. "cpu" is a DeviceError, and so is a GPU that fails the
    check, whatever cpu_fallback says.
    """
    requested = str(requested)
    if requested == "cpu":
        if require_gpu:
            raise DeviceError("this service requires a GPU (--require-gpu), but the job asks for the CPU")
        return "cpu", "cpu", None, {}
    index = 0 if requested == "auto" else int(requested)
    usable, reason, detail = probe(index)
    if usable:
        return str(index), f"cuda:{index}", None, detail
    if require_gpu:
        raise DeviceError(f"a GPU is required here (--require-gpu), but GPU {index} is not usable: {reason}; the job "
                          "was not trained on the CPU")
    if requested != "auto" and not cpu_fallback:
        raise DeviceError(f"GPU {requested} was requested but is not usable: {reason}")
    return "cpu", "cpu", reason, detail


def frozen_layers(mode: str, task: str, model) -> int:
    """How many leading layers keep their pretrained weights."""
    layers = len(model.model.model)
    if mode == "full":
        return 0
    if mode == "head":
        return layers - 1
    if task == "classify":
        return min(8, layers - 1)
    backbone = len((getattr(model.model, "yaml", None) or {}).get("backbone") or []) or 10
    return min(backbone, layers - 1)


def classification_args(augment: dict, data_dir: Path) -> dict:
    return dict(data=str(data_dir), scale=0.0, erasing=0.0, auto_augment=None, hsv_h=0.0, hsv_s=0.0,
                hsv_v=float(augment.get("hsv_v", 0.2)), fliplr=float(augment.get("fliplr", 0.5)),
                flipud=float(augment.get("flipud", 0.5)))


def region_args(augment: dict, data_yaml: Path) -> dict:
    return dict(data=str(data_yaml), hsv_h=0.0, hsv_s=0.0, hsv_v=float(augment.get("hsv_v", 0.2)),
                fliplr=float(augment.get("fliplr", 0.5)), flipud=float(augment.get("flipud", 0.5)),
                scale=0.2, translate=0.1, degrees=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0)


def _loss_values(loss) -> dict | None:
    """trainer.tloss is a dict of named losses in ultralytics 8.4 (a tensor in older versions)."""
    if loss is None:
        return None
    if isinstance(loss, dict):
        return {k: float(v) for k, v in loss.items()}
    try:
        values = [float(x) for x in loss.reshape(-1)]
        return {f"loss{k}": v for k, v in enumerate(values)}
    except Exception:
        return None


def numeric(d: dict | None) -> dict:
    out = {}
    for k, v in (d or {}).items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def short_metrics(metrics: dict) -> dict:
    """'metrics/accuracy_top1' -> 'accuracy_top1'; losses left out."""
    return {k.split("/", 1)[1]: v for k, v in metrics.items() if k.startswith("metrics/")}


def run(*, task: str, weights: Path, data: str, settings: dict, device: str, work_dir: Path, control: Control,
        reporter: Reporter, workers: int = 2) -> dict:
    """Trains and returns {'best', 'epochsRun', 'bestEpoch', 'frozenLayers', 'finalValMetrics', 'seconds', ...}."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.task != task:
        raise ValueError(f"{weights.name} is a {model.task} model, not {task}")
    frozen = frozen_layers(settings["trainingMode"], task, model)
    epochs = int(settings["epochs"])
    state = {"batch": 0, "epoch_start": time.time(), "epoch_open": False, "best_epoch": None,
             "last_line": time.monotonic(), "history": list(reporter.state.get("history") or [])}

    def progress_of(epoch_index: int, fraction: float) -> float:
        return round(0.05 + 0.85 * min(1.0, (epoch_index + fraction) / max(1, epochs)), 4)

    def on_train_start(trainer):
        reporter.log(f"training: {trainer.epochs} epochs, {len(trainer.train_loader)} batches per epoch, "
                     f"device {trainer.device}, AMP {bool(trainer.amp)}, {frozen} frozen layers")

    def on_train_epoch_start(trainer):
        state["batch"] = 0
        state["epoch_start"] = time.time()
        state["epoch_open"] = True

    def on_train_batch_end(trainer):
        state["batch"] += 1
        nb = len(trainer.train_loader)
        step = max(1, nb // 10)
        due = state["batch"] == nb or state["batch"] % step == 0 or time.monotonic() - state["last_line"] > 60
        if due:
            try:  # progress reporting must never stop training
                loss = _loss_values(trainer.tloss)
                reporter.update(event="batch", data={"batch": state["batch"], "batches": nb, "loss": loss},
                                epoch=trainer.epoch + 1, epochs=trainer.epochs,
                                progress=progress_of(trainer.epoch, state["batch"] / nb))
                state["last_line"] = time.monotonic()
            except Exception as exc:
                reporter.log(f"progress report failed: {exc}")
        control.check()  # raises Cancelled; waits while the inspecting lease is live

    def on_fit_epoch_end(trainer):
        metrics = numeric(trainer.metrics)
        # Ultralytics calls this once more after the last epoch (also after an early stop), for the final
        # validation of best.pt, without an epoch start before it: that is not an extra epoch.
        if not state["epoch_open"]:
            reporter.event("final_validation", metrics=metrics)
            return
        state["epoch_open"] = False
        epoch = trainer.epoch + 1
        if trainer.fitness is not None and trainer.best_fitness is not None and \
                float(trainer.fitness) >= float(trainer.best_fitness):
            state["best_epoch"] = epoch
        losses = _loss_values(trainer.tloss) or {}
        lr = numeric(getattr(trainer, "lr", None))
        entry = {
            "epoch": epoch,
            "trainLoss": sum(losses.values()) if losses else None,
            "valLoss": sum(v for k, v in metrics.items() if k.startswith("val/") and "loss" in k) or None,
            "metrics": short_metrics(metrics),
            "lr": next(iter(lr.values()), None),
            "seconds": round(time.time() - state["epoch_start"], 2),
        }
        state["history"].append(entry)
        reporter.update(event="epoch", data={"entry": entry}, epoch=epoch, epochs=trainer.epochs,
                        progress=progress_of(epoch, 0.0), history=state["history"], bestEpoch=state["best_epoch"])
        state["last_line"] = time.monotonic()

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    augment = settings.get("augment") or {}
    task_args = classification_args(augment, Path(data)) if task == "classify" else region_args(augment, Path(data))
    train_args = dict(
        epochs=epochs, imgsz=int(settings["tileSize"]), batch=int(settings["batch"]), device=device,
        seed=int(settings["seed"]), deterministic=True, patience=int(settings["patience"]), workers=int(workers),
        project=str(Path(work_dir) / "ultra"), name="train", exist_ok=True, plots=False, val=True, cache=False,
        verbose=True, optimizer="auto",
    )
    if frozen > 0:
        train_args["freeze"] = frozen
    train_args.update(task_args)
    reporter.log("train arguments: " + ", ".join(f"{k}={v}" for k, v in train_args.items()))
    started = time.time()
    model.train(**train_args)
    seconds = time.time() - started
    trainer = model.trainer
    save_dir = Path(trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    final = numeric(trainer.metrics)
    return {
        "best": best if best.exists() else last,
        "epochsRun": int(trainer.epoch) + 1,
        "epochs": int(trainer.epochs),
        "bestEpoch": state["best_epoch"],
        "frozenLayers": frozen,
        "finalValMetrics": final,
        "valMetrics": short_metrics(final),
        "seconds": round(seconds - control.paused_seconds, 1),
        "pausedSeconds": round(control.paused_seconds, 1),
    }
