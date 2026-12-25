"""Jobs on the service side: the folder of each job, the FIFO queue, the worker process and its watchdog.

    <dataRoot>/jobs/<id>/request.json  state.json  progress.jsonl  log.txt  work/  package.zip

Jobs run one at a time, first in, first out, each in its own worker process at below-normal priority. A worker that
writes no progress for watchdogMinutes is stopped (process tree) and its job fails with "no progress". While the
inspecting lease is live the watchdog waits, because the worker is paused on purpose. When the service starts, jobs
it finds unfinished are marked failed with "service restarted"; version 1 does not resume them.
"""
from __future__ import annotations

import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from .common import read_json, utc_now, write_json
from .control import CANCEL_FILE, PROGRESS_FILE, STATE_FILE, lease_live, write_lease

TERMINAL = ("done", "failed", "cancelled")
RUNNING = ("checking", "training", "exporting", "evaluating")
STATES = ("queued",) + RUNNING + TERMINAL


class JobError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        super().__init__(message)


def new_job_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(2)


def kill_tree(proc: subprocess.Popen) -> None:
    """Stops a worker and everything it started (data loader processes)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def default_worker_command(job_dir: Path) -> list[str]:
    return [sys.executable, "-m", "dys_trainer", "worker", str(job_dir)]


class JobManager:
    def __init__(self, data_root: Path, weights_dir: Path, watchdog_minutes: float = 20.0, worker_command=None,
                 poll_seconds: float = 0.5, log=None, preflight=None):
        self.data_root = Path(data_root).resolve()
        self.jobs_dir = self.data_root / "jobs"
        self.weights_dir = Path(weights_dir)
        self.watchdog_minutes = float(watchdog_minutes)
        self.worker_command = worker_command or default_worker_command
        self.poll = poll_seconds
        self.log = log or (lambda m: print(f"{utc_now()} {m}", flush=True))
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._queue: deque[str] = deque()
        self._known: set[str] = set()
        self._running_id: str | None = None
        self._proc: subprocess.Popen | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        self._lease_until = 0.0
        # called just before each worker starts: returns the readiness problems ([] when ready); see Readiness
        self.preflight = preflight

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.recover()
        self._thread = threading.Thread(target=self._run, name="job-scheduler", daemon=True)
        self._thread.start()

    def stop(self, kill_running: bool = True) -> None:
        with self._lock:
            self._stop = True
            self._wake.notify_all()
            proc, job = self._proc, self._running_id
        if kill_running and proc is not None:
            kill_tree(proc)
            self._finish_unfinished(job, "service stopped while the job ran")
        if self._thread:
            self._thread.join(timeout=15)

    def recover(self) -> None:
        """Marks jobs left unfinished by an earlier run of the service as failed ("service restarted")."""
        for job_dir in sorted(self.jobs_dir.iterdir()) if self.jobs_dir.exists() else []:
            if not (job_dir / STATE_FILE).is_file():
                continue
            self._known.add(job_dir.name)
            try:
                state = read_json(job_dir / STATE_FILE)
            except Exception:
                continue
            if state.get("state") not in TERMINAL:
                was = state.get("state")
                state.update(state="failed", error="service restarted", finishedUtc=utc_now(), paused=False,
                             pauseReason=None)
                write_json(job_dir / STATE_FILE, state)
                self.log(f"job {job_dir.name} was {was} when the service stopped: marked failed")
                from .worker import remove_tree

                remove_tree(job_dir / "work")

    # ------------------------------------------------------------------ requests

    def submit(self, request: dict) -> dict:
        with self._lock:
            job_id = new_job_id()
            while (self.jobs_dir / job_id).exists():
                job_id = new_job_id()
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True)
            write_json(job_dir / "request.json", request)
            state = {
                "id": job_id, "model": request["model"], "task": request["task"], "baseModel": request["baseModel"],
                "state": "queued", "epoch": 0, "epochs": request["settings"]["epochs"], "progress": 0.0,
                "device": None, "deviceRequested": request["settings"]["device"], "deviceFallback": None,
                "paused": False, "pauseReason": None, "history": [], "createdUtc": utc_now(), "startedUtc": None,
                "finishedUtc": None, "error": None, "requestedBy": request.get("requestedBy"),
            }
            write_json(job_dir / STATE_FILE, state)
            (job_dir / "log.txt").touch()
            (job_dir / PROGRESS_FILE).touch()
            self._known.add(job_id)
            self._queue.append(job_id)
            self._wake.notify_all()
            self.log(f"job {job_id} queued: {request['task']} {request['baseModel']} for {request['model']}")
            return {"id": job_id, "state": "queued"}

    def job_dir(self, job_id: str) -> Path:
        if not job_id or "/" in job_id or "\\" in job_id or job_id.startswith(".") or job_id not in self._known:
            raise JobError(404, "not_found", f"job {job_id} not found")
        path = self.jobs_dir / job_id
        if not (path / STATE_FILE).is_file():
            raise JobError(404, "not_found", f"job {job_id} not found")
        return path

    def state(self, job_id: str) -> dict:
        return read_json(self.job_dir(job_id) / STATE_FILE)

    def details(self, job_id: str, tail: int = 20) -> dict:
        state = self.state(job_id)
        state["logTail"] = log_tail(self.job_dir(job_id) / "log.txt", tail)
        with self._lock:
            if state.get("state") == "queued" and job_id in self._queue:
                state["queuePosition"] = list(self._queue).index(job_id) + 1
        return state

    def list(self) -> list[dict]:
        out = []
        for job_id in list(self._known):
            try:
                s = read_json(self.jobs_dir / job_id / STATE_FILE)
            except Exception:
                continue
            out.append({"id": s.get("id", job_id), "model": s.get("model"), "task": s.get("task"),
                        "state": s.get("state"), "createdUtc": s.get("createdUtc")})
        out.sort(key=lambda j: (j.get("createdUtc") or "", j["id"]), reverse=True)
        return out

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            job_dir = self.job_dir(job_id)
            state = read_json(job_dir / STATE_FILE)
            if state.get("state") in TERMINAL:
                raise JobError(409, "conflict", f"job {job_id} is already {state['state']}")
            (job_dir / CANCEL_FILE).touch()
            if job_id in self._queue:
                self._queue.remove(job_id)
                state.update(state="cancelled", finishedUtc=utc_now())
                write_json(job_dir / STATE_FILE, state)
                self.log(f"job {job_id} cancelled while queued")
                return {"id": job_id, "state": "cancelled"}
            self.log(f"job {job_id}: cancel requested; the worker stops after the current batch")
            return {"id": job_id, "state": state.get("state"), "cancelRequested": True}

    def delete(self, job_id: str) -> dict:
        from .worker import remove_tree

        job_dir = self.job_dir(job_id)
        deadline = time.monotonic() + 15
        while True:
            with self._lock:
                if job_id != self._running_id:
                    if job_id in self._queue:
                        self._queue.remove(job_id)
                    self._known.discard(job_id)
                    break
            # a worker that has written its last state is about to exit: wait for it rather than refuse
            finished = read_json(job_dir / STATE_FILE).get("state") in TERMINAL
            if not finished or time.monotonic() > deadline:
                raise JobError(409, "conflict", f"job {job_id} is running; cancel it first")
            time.sleep(0.1)
        remove_tree(job_dir)
        if job_dir.exists():
            raise JobError(500, "delete_failed", f"could not remove every file of job {job_id}")
        self.log(f"job {job_id} deleted")
        return {"id": job_id, "deleted": True}

    def package_path(self, job_id: str) -> Path:
        job_dir = self.job_dir(job_id)
        state = read_json(job_dir / STATE_FILE)
        if state.get("state") != "done":
            raise JobError(409, "not_done", f"job {job_id} is {state.get('state')}; a package exists only when it is "
                                            "done")
        path = job_dir / "package.zip"
        if not path.is_file():
            raise JobError(409, "no_package", f"job {job_id} has no package.zip")
        return path

    def report(self, job_id: str) -> dict:
        import json
        import zipfile

        with zipfile.ZipFile(self.package_path(job_id)) as zf:
            return json.loads(zf.read("report.json").decode("utf-8"))

    def set_lease(self, inspecting: bool, ttl_seconds: float) -> dict:
        doc = write_lease(self.data_root, inspecting, ttl_seconds)
        with self._lock:
            self._lease_until = doc["until"]
        return doc

    @property
    def busy(self) -> bool:
        return self._running_id is not None

    @property
    def queued(self) -> int:
        return len(self._queue)

    @property
    def running_id(self) -> str | None:
        return self._running_id

    # ------------------------------------------------------------------ scheduler

    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stop:
                    self._wake.wait(timeout=1.0)
                if self._stop:
                    return
                job_id = self._queue.popleft()
                self._running_id = job_id
            try:
                self._run_one(job_id)
            except Exception as exc:  # the scheduler must survive anything one job does
                self.log(f"job {job_id}: scheduler error {type(exc).__name__}: {exc}")
                self._finish_unfinished(job_id, f"service error: {type(exc).__name__}: {exc}")
            finally:
                with self._lock:
                    self._running_id = None
                    self._proc = None

    def _run_one(self, job_id: str) -> None:
        job_dir = self.jobs_dir / job_id
        if not (job_dir / STATE_FILE).is_file():
            return
        state = read_json(job_dir / STATE_FILE)
        if state.get("state") != "queued":
            return
        if self._refused_by_preflight(job_id, job_dir, state):
            return
        request = read_json(job_dir / "request.json")
        watchdog = float(request.get("settings", {}).get("watchdogMinutes") or self.watchdog_minutes) * 60.0
        env = dict(os.environ)
        env["DYS_WEIGHTS_DIR"] = str(self.weights_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
            kwargs["preexec_fn"] = lambda: os.nice(10)
        with open(job_dir / "log.txt", "ab") as log_file:
            proc = subprocess.Popen(self.worker_command(job_dir), stdout=log_file, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=str(job_dir), env=env, **kwargs)
        with self._lock:
            self._proc = proc
        self.log(f"job {job_id} started: worker process {proc.pid}")
        progress = job_dir / PROGRESS_FILE
        last_size = progress.stat().st_size if progress.exists() else 0
        last_change = time.monotonic()
        killed_reason = None
        while proc.poll() is None:
            time.sleep(self.poll)
            try:
                size = progress.stat().st_size
            except OSError:
                size = last_size
            now = time.monotonic()
            if size != last_size:
                last_size, last_change = size, now
            elif lease_live(self.data_root):
                last_change = now  # paused on purpose: the watchdog waits
            if now - last_change > watchdog:
                minutes = watchdog / 60.0
                killed_reason = f"no progress for {minutes:g} minutes: the worker was stopped by the watchdog"
                self.log(f"job {job_id}: {killed_reason}")
                kill_tree(proc)
                break
        code = proc.wait()
        if killed_reason:
            self._finish_unfinished(job_id, killed_reason, force=True)
        else:
            self._finish_unfinished(job_id, f"the worker ended with exit code {code} without a result")
        state = read_json(job_dir / STATE_FILE)
        self.log(f"job {job_id} ended: {state.get('state')}" + (f" ({state.get('error')})" if state.get("error") else ""))

    def _refused_by_preflight(self, job_id: str, job_dir: Path, state: dict) -> bool:
        """Runs the readiness checks again just before the worker starts. A machine that is no longer ready (a GPU
        that went away, a full disk) fails the job here, so it is never trained on the wrong device."""
        if self.preflight is None:
            return False
        try:
            problems = list(self.preflight() or [])
        except Exception as exc:
            problems = [{"code": "internal", "message": f"the readiness check failed: {type(exc).__name__}: {exc}"}]
        if not problems:
            return False
        reason = "not started: this machine is not ready to train: " + "; ".join(
            f"{p.get('message')} ({p.get('code')})" for p in problems)
        state.update(state="failed", error=reason, problems=problems, finishedUtc=utc_now(), paused=False,
                     pauseReason=None)
        write_json(job_dir / STATE_FILE, state)
        self.log(f"job {job_id}: {reason}")
        return True

    def _finish_unfinished(self, job_id: str | None, reason: str, force: bool = False) -> None:
        """After the worker is gone: a job that is not in a final state fails with `reason`; work/ is removed."""
        if not job_id:
            return
        from .worker import remove_tree

        job_dir = self.jobs_dir / job_id
        if not (job_dir / STATE_FILE).is_file():
            return
        state = read_json(job_dir / STATE_FILE)
        if force or state.get("state") not in TERMINAL:
            if state.get("state") == "done" and not force:
                return
            state.update(state="failed", error=reason, finishedUtc=utc_now(), paused=False, pauseReason=None)
            write_json(job_dir / STATE_FILE, state)
            pkg = job_dir / "package.zip"
            if pkg.exists():
                pkg.unlink()
        remove_tree(job_dir / "work")


def log_tail(path: Path, lines: int = 20) -> list[str]:
    """The last lines of log.txt, with progress-bar carriage returns resolved to their last state."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    import re

    data = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", data)
    out = []
    for raw in data.split("\n"):
        line = raw.rstrip("\r").split("\r")[-1].rstrip()
        if line:
            out.append(line)
    return out[-lines:]
