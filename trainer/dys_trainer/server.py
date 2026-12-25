"""The trainer's HTTP API (docs/CONTRACT.md, section 2), on the standard library's ThreadingHTTPServer.

Errors are answered as {"error": "<message naming the field or file>", "code": "<code>"} with an HTTP status.
"""
from __future__ import annotations

import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import PROTOCOL, SERVICE_NAME, __version__, readiness
from .common import dumps, package_versions, utc_now
from .control import lease_until
from .jobs import JobError, JobManager
from .settings import TASKS, FieldError, allowed_settings, base_models, validate_request

MAX_BODY = 1 << 20
JOB = r"(?P<id>[A-Za-z0-9-]{1,64})"
ROUTES = [
    ("GET", re.compile(r"^/v1/info$"), "info"),
    ("GET", re.compile(r"^/v1/health$"), "health"),
    ("POST", re.compile(r"^/v1/health/check$"), "health_check"),
    ("POST", re.compile(r"^/v1/jobs$"), "create_job"),
    ("GET", re.compile(r"^/v1/jobs$"), "list_jobs"),
    ("GET", re.compile(rf"^/v1/jobs/{JOB}$"), "get_job"),
    ("DELETE", re.compile(rf"^/v1/jobs/{JOB}$"), "delete_job"),
    ("POST", re.compile(rf"^/v1/jobs/{JOB}/cancel$"), "cancel_job"),
    ("GET", re.compile(rf"^/v1/jobs/{JOB}/report$"), "get_report"),
    ("GET", re.compile(rf"^/v1/jobs/{JOB}/package$"), "get_package"),
    ("PUT", re.compile(r"^/v1/inspecting$"), "put_inspecting"),
    ("GET", re.compile(r"^/v1/inspecting$"), "get_inspecting"),
]


def probe_device(timeout: float = 180.0) -> dict:
    """The GPU check, run in a child process so a hung driver cannot block the service (readiness.probe_environment)."""
    return readiness.probe_environment(timeout)


class Service:
    """The service's state: the job manager and the readiness checks (docs/CONTRACT.md, section 2, Readiness).

    `checker` returns a readiness result (readiness.collect); tests give a stand-in. `require_gpu` is the service's
    --require-gpu: without a usable GPU the service is not ready, and jobs never run on the CPU.
    """

    def __init__(self, data_root: Path, weights_dir: Path, watchdog_minutes: float = 20.0, worker_command=None,
                 log=None, require_gpu: bool = False, checker=None):
        self.data_root = Path(data_root).resolve()
        self.weights_dir = Path(weights_dir).resolve()
        self.watchdog_minutes = float(watchdog_minutes)
        self.require_gpu = bool(require_gpu)
        self.log = log or (lambda m: print(f"{utc_now()} {m}", flush=True))
        if checker is None:
            def checker():
                return readiness.collect(self.data_root, self.weights_dir, self.require_gpu)
        self.readiness = readiness.Readiness(checker, self.require_gpu, log=self.log)
        self.jobs = JobManager(self.data_root, self.weights_dir, watchdog_minutes, worker_command, log=self.log,
                               preflight=self.preflight)
        self.packages = None

    def start(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.jobs.start()
        self.readiness.start()

    def stop(self) -> None:
        self.jobs.stop()

    def preflight(self) -> list:
        """The readiness checks again, just before a worker starts: [] when ready, else the problems."""
        result = self.readiness.run()
        return [] if result.get("ready") else list(result.get("problems") or [])

    @property
    def device(self) -> dict:
        result = self.readiness.result
        if result is None or not result.get("device"):
            return {"cudaAvailable": None, "usable": False, "gpu": None, "reason": "the GPU check is still running"}
        return result["device"]

    def info(self) -> dict:
        if self.packages is None:
            self.packages = package_versions()
        return {
            "service": SERVICE_NAME, "version": __version__, "protocol": PROTOCOL,
            "packages": self.packages, "tasks": list(TASKS),
            "baseModels": base_models(self.weights_dir),
            "settings": allowed_settings(self.watchdog_minutes, self.require_gpu),
            "device": self.device,
            "requireGpu": self.require_gpu,
            "weightsDir": str(self.weights_dir),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = f"{SERVICE_NAME}/{__version__}"
    protocol_version = "HTTP/1.1"
    service: Service = None  # set by make_server

    # -------------------------------------------------------------- plumbing

    def log_message(self, fmt, *args):  # quiet: the service logs jobs, not every request
        if os.environ.get("DYS_HTTP_LOG"):
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status: int, obj) -> None:
        self._send(status, dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def send_error_json(self, status: int, code: str, message: str, extra: dict | None = None,
                        fields: dict | None = None) -> None:
        body = dumps({"error": message, "code": code, **(fields or {})}).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", extra)

    def read_json_body(self):
        length = self.headers.get("Content-Length")
        if length is None:
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                raise FieldError("body", "chunked bodies are not supported; send Content-Length", "bad_request")
            raise FieldError("body", "a JSON body with Content-Length is needed", "bad_request")
        try:
            n = int(length)
        except ValueError:
            raise FieldError("body", "Content-Length is not a number", "bad_request")
        if n > MAX_BODY:
            raise FieldError("body", f"larger than {MAX_BODY} bytes", "too_large", 413)
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8-sig")) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FieldError("body", f"not valid UTF-8 JSON ({exc})", "bad_json")

    def _dispatch(self, method: str) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        allowed = []
        for m, pattern, name in ROUTES:
            match = pattern.match(path)
            if not match:
                continue
            if m != method:
                allowed.append(m)
                continue
            try:
                getattr(self, name)(**match.groupdict())
            except FieldError as exc:
                self.send_error_json(exc.status, exc.code, str(exc))
            except JobError as exc:
                self.send_error_json(exc.status, exc.code, str(exc))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                self.service.log(f"{method} {path}: {type(exc).__name__}: {exc}")
                self.send_error_json(500, "internal", f"{type(exc).__name__}: {exc}")
            return
        if allowed:
            self.send_error_json(405, "method_not_allowed", f"{method} is not allowed on {path}",
                                 {"Allow": ", ".join(sorted(set(allowed)))})
        else:
            self.send_error_json(404, "not_found", f"no such endpoint: {path}")

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_DELETE(self):
        self._dispatch("DELETE")

    # -------------------------------------------------------------- endpoints

    def info(self):
        self.send_json(200, self.service.info())

    def _health_body(self) -> dict:
        jobs = self.service.jobs
        body = {"ok": True, "busy": jobs.busy, "queued": jobs.queued, "running": jobs.running_id}
        body.update(self.service.readiness.snapshot())
        return body

    def health(self):
        self.send_json(200, self._health_body())

    def health_check(self):
        self.service.readiness.run()
        self.send_json(200, self._health_body())

    def create_job(self):
        body = self.read_json_body()  # read first, so the connection stays in step even when the answer is 503
        state = self.service.readiness.snapshot()
        if not state["ready"]:
            problems = state["problems"]
            message = "this machine is not ready to train: " + "; ".join(p["message"] for p in problems)
            self.send_error_json(503, "not_ready", message, {"Retry-After": "10"} if state["checking"] else None,
                                 {"problems": problems})
            return
        request = validate_request(body, self.service.weights_dir, self.service.watchdog_minutes,
                                   require_gpu=self.service.require_gpu)
        self.send_json(202, self.service.jobs.submit(request))

    def list_jobs(self):
        self.send_json(200, {"jobs": self.service.jobs.list()})

    def get_job(self, id):
        self.send_json(200, self.service.jobs.details(id))

    def delete_job(self, id):
        self.send_json(200, self.service.jobs.delete(id))

    def cancel_job(self, id):
        self.send_json(202, self.service.jobs.cancel(id))

    def get_report(self, id):
        self.send_json(200, self.service.jobs.report(id))

    def get_package(self, id):
        path = self.service.jobs.package_path(id)
        size = path.stat().st_size
        state = self.service.jobs.state(id)
        name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{state.get('model', 'model')}-{id}.zip")
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def put_inspecting(self):
        body = self.read_json_body()
        if not isinstance(body, dict):
            raise FieldError("body", "a JSON object is needed")
        inspecting = body.get("inspecting")
        if not isinstance(inspecting, bool):
            raise FieldError("inspecting", "true or false is needed")
        ttl = body.get("ttlSeconds", 10)
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not 1 <= ttl <= 3600:
            raise FieldError("ttlSeconds", "a number of seconds from 1 to 3600 is needed")
        doc = self.service.jobs.set_lease(inspecting, float(ttl))
        self.send_json(200, {"inspecting": doc["inspecting"], "ttlSeconds": float(ttl) if inspecting else 0,
                             "untilUtc": doc["untilUtc"]})

    def get_inspecting(self):
        import time

        until = lease_until(self.service.data_root)
        live = until > time.time()
        self.send_json(200, {"inspecting": live, "secondsLeft": round(until - time.time(), 1) if live else 0})


def make_server(service: Service, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"service": service})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(host: str, port: int, data_root: Path, weights_dir: Path, watchdog_minutes: float,
          require_gpu: bool = False) -> int:
    service = Service(data_root, weights_dir, watchdog_minutes, require_gpu=require_gpu)
    try:
        server = make_server(service, host, port)
    except OSError as exc:
        service.log(f"cannot listen on {host}:{port}: {exc} (is another program using the port?)")
        return 2
    service.start()
    service.log(f"{SERVICE_NAME} {__version__} listening on http://{host}:{server.server_address[1]} "
                f"(data root {service.data_root}, weights {service.weights_dir}"
                + (", GPU required" if require_gpu else "") + "); readiness check running")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        service.log("stopping")
    finally:
        server.server_close()
        service.stop()
    return 0
