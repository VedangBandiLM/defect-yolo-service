"""How a worker reports and how it is steered, through files in the job folder and the data root.

    <jobDir>/state.json        the job's state, written atomically (the worker owns it while it runs)
    <jobDir>/progress.jsonl    one JSON line per event; the service's watchdog watches it grow
    <jobDir>/cancel            appears when the job is cancelled: the worker stops after the current batch
    <dataRoot>/inspecting.json the inspecting lease {"inspecting": true, "until": <epoch seconds>}: while it is live
                               the worker waits between batches
"""
from __future__ import annotations

import time
from pathlib import Path

from .common import append_line, read_json, utc_now, write_json

CANCEL_FILE = "cancel"
LEASE_FILE = "inspecting.json"
STATE_FILE = "state.json"
PROGRESS_FILE = "progress.jsonl"


class Cancelled(Exception):
    """The job was cancelled; the worker stops and leaves no package."""


def lease_until(data_root: Path) -> float:
    """Epoch seconds until which the inspecting lease is live; 0 when there is none."""
    try:
        lease = read_json(Path(data_root) / LEASE_FILE, retries=5)
    except (FileNotFoundError, ValueError, PermissionError, OSError):
        return 0.0
    if not isinstance(lease, dict) or not lease.get("inspecting"):
        return 0.0
    try:
        return float(lease.get("until") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def lease_live(data_root: Path, now: float | None = None) -> bool:
    return lease_until(data_root) > (time.time() if now is None else now)


def write_lease(data_root: Path, inspecting: bool, ttl_seconds: float) -> dict:
    until = time.time() + ttl_seconds if inspecting else 0.0
    doc = {"inspecting": bool(inspecting), "until": until,
           "untilUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(until)) if inspecting else None}
    write_json(Path(data_root) / LEASE_FILE, doc)
    return doc


class Reporter:
    """Writes state.json and progress.jsonl for one job."""

    def __init__(self, job_dir: Path):
        self.dir = Path(job_dir)
        try:
            self.state = read_json(self.dir / STATE_FILE)
        except FileNotFoundError:
            self.state = {}

    def event(self, event: str, **data) -> None:
        append_line(self.dir / PROGRESS_FILE, {"time": utc_now(), "event": event, **data})

    def update(self, event: str | None = None, data: dict | None = None, **fields) -> None:
        self.state.update(fields)
        write_json(self.dir / STATE_FILE, self.state)
        if event:
            payload = {k: v for k, v in fields.items() if k != "history"}
            payload.update(data or {})
            self.event(event, **payload)

    def log(self, message: str) -> None:
        print(f"{utc_now()} {message}", flush=True)


class Control:
    """Checked between batches and between steps: stops on cancel, waits while the inspecting lease is live."""

    def __init__(self, job_dir: Path, data_root: Path, reporter: Reporter | None = None, poll: float = 0.25,
                 heartbeat: float = 30.0):
        self.job_dir = Path(job_dir)
        self.data_root = Path(data_root)
        self.reporter = reporter
        self.poll = poll
        self.heartbeat = heartbeat
        self.paused_seconds = 0.0

    def cancel_requested(self) -> bool:
        return (self.job_dir / CANCEL_FILE).exists()

    def check(self) -> None:
        if self.cancel_requested():
            raise Cancelled()
        if not lease_live(self.data_root):
            return
        start = time.monotonic()
        last_beat = start
        if self.reporter:
            self.reporter.update(event="paused", paused=True, pauseReason="inspecting")
            self.reporter.log("paused: the inspecting lease is live")
        try:
            while lease_live(self.data_root):
                if self.cancel_requested():
                    raise Cancelled()
                time.sleep(self.poll)
                if self.reporter and time.monotonic() - last_beat >= self.heartbeat:
                    self.reporter.event("paused", pauseReason="inspecting",
                                        seconds=round(time.monotonic() - start, 1))
                    last_beat = time.monotonic()
        finally:
            self.paused_seconds += time.monotonic() - start
            if self.reporter:
                self.reporter.update(event="resumed", paused=False, pauseReason=None)
                self.reporter.log(f"resumed after {time.monotonic() - start:.1f} s")
        if self.cancel_requested():
            raise Cancelled()
