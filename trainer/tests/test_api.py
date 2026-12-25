"""The HTTP API with a stand-in worker: validation, the job life cycle, FIFO, cancel, the pause lease, the watchdog
and recovery after a restart. The real worker is covered by test_e2e."""
import io
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from dys_trainer.common import read_json, write_json
from dys_trainer.jobs import JobManager
from dys_trainer.samples import generate_dataset
from dys_trainer.server import Service, make_server

from .helpers import remove, temp_dir

FAKE = str(Path(__file__).resolve().parent / "fake_worker.py")


def ready_result(**over) -> dict:
    """A readiness result as readiness.collect returns it, for a ready machine without a GPU."""
    doc = {"ready": True, "checkedUtc": "2026-12-26T08:00:00Z", "requireGpu": False,
           "gpu": {"usable": False, "name": None, "capability": None, "driver": None, "torchCuda": None,
                   "reason": "stand-in: no GPU"},
           "problems": [], "warnings": [{"code": "gpu", "message": "No usable GPU, so jobs run on the CPU."}],
           "checks": [], "device": {"cudaAvailable": False, "usable": False, "reason": "stand-in: no GPU", "gpu": None}}
    doc.update(over)
    return doc


class Client:
    def __init__(self, base: str):
        self.base = base

    def call(self, method: str, path: str, body=None, raw: bytes | None = None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                payload, status, ctype, headers = r.read(), r.status, r.headers.get("Content-Type", ""), r.headers
        except urllib.error.HTTPError as e:
            payload, status, ctype, headers = e.read(), e.code, e.headers.get("Content-Type", ""), e.headers
        if ctype.startswith("application/json"):
            return status, json.loads(payload.decode("utf-8")), headers
        return status, payload, headers


class ApiTestBase(unittest.TestCase):
    watchdog_minutes = 0.05  # 3 s: short enough to test, much longer than the stand-in's gaps between lines

    @classmethod
    def setUpClass(cls):
        cls.tmp = temp_dir()
        cls.weights = cls.tmp / "weights"
        cls.weights.mkdir()
        (cls.weights / "yolo26n-cls.pt").write_bytes(b"stand-in weights")
        cls.ds = generate_dataset(cls.tmp / "ds", per_class=4, size_range=(30, 50), long_every=0)
        cls.service = Service(cls.tmp / "root", cls.weights, watchdog_minutes=cls.watchdog_minutes,
                              worker_command=lambda d: [sys.executable, FAKE, str(d)], checker=ready_result,
                              log=lambda m: None)
        cls.service.jobs.poll = 0.1
        cls.service.start()
        cls.service.readiness.wait(10)  # the stand-in check is instant; wait for it so jobs are accepted
        cls.server = make_server(cls.service, "127.0.0.1", 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        cls.thread.start()
        cls.api = Client(f"http://127.0.0.1:{cls.server.server_address[1]}")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.service.stop()
        remove(cls.tmp)

    def job_body(self, model="fake ok", **over):
        body = {"model": model, "task": "classify", "baseModel": "yolo26n-cls.pt", "settings": {"epochs": 1},
                "dataset": {"path": str(Path(self.ds["path"]).resolve()), "sha256": self.ds["sha256"]}}
        body.update(over)
        return body

    def submit(self, model="fake ok") -> str:
        status, body, _ = self.api.call("POST", "/v1/jobs", self.job_body(model))
        self.assertEqual(status, 202, body)
        self.assertEqual(body["state"], "queued")
        return body["id"]

    def wait(self, job_id: str, predicate, timeout: float = 30.0) -> dict:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            status, job, _ = self.api.call("GET", f"/v1/jobs/{job_id}")
            self.assertEqual(status, 200, job)
            if predicate(job):
                return job
            time.sleep(0.05)
        self.fail(f"job {job_id} did not reach the expected state; last: {job.get('state')}")

    def wait_state(self, job_id: str, *states, timeout: float = 30.0) -> dict:
        return self.wait(job_id, lambda j: j["state"] in states, timeout)


class ApiTests(ApiTestBase):
    def test_health_and_info(self):
        status, health, _ = self.api.call("GET", "/v1/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertIn("busy", health)
        self.assertIn("queued", health)
        status, info, _ = self.api.call("GET", "/v1/info")
        self.assertEqual(status, 200)
        self.assertEqual((info["service"], info["protocol"]), ("defect-yolo-trainer", 1))
        self.assertEqual(info["tasks"], ["classify", "segment", "detect"])
        for key in ("python", "ultralytics", "torch", "onnxruntime"):
            self.assertIn(key, info["packages"])
        cls_models = {m["name"]: m for m in info["baseModels"]["classify"]}
        self.assertTrue(cls_models["yolo26n-cls.pt"]["available"])
        self.assertFalse(cls_models["yolo26m-cls.pt"]["available"])
        self.assertEqual(info["settings"]["tileSize"]["default"], 320)
        self.assertEqual(info["settings"]["epochs"], {"min": 1, "max": 300, "default": 40})
        self.assertIn("usable", info["device"])

    def test_errors_name_the_field(self):
        status, body, _ = self.api.call("POST", "/v1/jobs", self.job_body(settings={"epochs": 0}))
        self.assertEqual(status, 400)
        self.assertEqual(body["code"], "invalid_field")
        self.assertIn("settings.epochs", body["error"])
        status, body, _ = self.api.call("POST", "/v1/jobs", self.job_body(baseModel="yolo26s-cls.pt"))
        self.assertEqual((status, body["code"]), (400, "weights_missing"))
        status, body, _ = self.api.call("POST", "/v1/jobs", raw=b"{not json")
        self.assertEqual((status, body["code"]), (400, "bad_json"))
        status, body, _ = self.api.call("GET", "/v1/nothing")
        self.assertEqual((status, body["code"]), (404, "not_found"))
        status, body, headers = self.api.call("DELETE", "/v1/health")
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "GET")
        status, body, _ = self.api.call("GET", "/v1/jobs/20990101-000000-abcd")
        self.assertEqual(status, 404)
        status, body, _ = self.api.call("PUT", "/v1/inspecting", {"ttlSeconds": 5})
        self.assertEqual(status, 400)
        self.assertIn("inspecting", body["error"])

    def test_job_life_cycle(self):
        job_id = self.submit("fake ok")
        job = self.wait_state(job_id, "done", "failed")
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(job["progress"], 1.0)
        self.assertEqual(len(job["history"]), 1)
        self.assertIsInstance(job["logTail"], list)
        self.assertTrue(any("fake worker" in line for line in job["logTail"]))
        status, report, _ = self.api.call("GET", f"/v1/jobs/{job_id}/report")
        self.assertEqual((status, report["format"]), (200, "dys-report-1"))
        status, data, headers = self.api.call("GET", f"/v1/jobs/{job_id}/package")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "application/zip")
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            self.assertIn("check.json", zf.namelist())
        status, listing, _ = self.api.call("GET", "/v1/jobs")
        self.assertEqual(status, 200)
        ids = [j["id"] for j in listing["jobs"]]
        self.assertIn(job_id, ids)
        self.assertEqual(set(listing["jobs"][0]), {"id", "model", "task", "state", "createdUtc"})
        created = [j["createdUtc"] for j in listing["jobs"]]
        self.assertEqual(created, sorted(created, reverse=True))
        job_dir = self.service.data_root / "jobs" / job_id
        for name in ("request.json", "state.json", "progress.jsonl", "log.txt", "package.zip"):
            self.assertTrue((job_dir / name).is_file(), name)
        self.assertFalse((job_dir / "work").exists())
        status, body, _ = self.api.call("DELETE", f"/v1/jobs/{job_id}")
        self.assertEqual((status, body["deleted"]), (200, True))
        self.assertFalse(job_dir.exists())
        self.assertEqual(self.api.call("GET", f"/v1/jobs/{job_id}")[0], 404)

    def test_conflicts_while_running_and_cancel_after_a_batch(self):
        job_id = self.submit("fake slow")
        self.wait_state(job_id, "training")
        for path in (f"/v1/jobs/{job_id}/report", f"/v1/jobs/{job_id}/package"):
            status, body, _ = self.api.call("GET", path)
            self.assertEqual(status, 409, path)
        self.assertEqual(self.api.call("DELETE", f"/v1/jobs/{job_id}")[0], 409)
        status, body, _ = self.api.call("POST", f"/v1/jobs/{job_id}/cancel")
        self.assertEqual(status, 202)
        job = self.wait_state(job_id, "cancelled", "done", "failed", timeout=10)
        self.assertEqual(job["state"], "cancelled")
        self.assertLess(job["progress"], 0.9)  # stopped long before the 120 batches were done
        self.assertEqual(self.api.call("GET", f"/v1/jobs/{job_id}/package")[0], 409)
        self.assertEqual(self.api.call("POST", f"/v1/jobs/{job_id}/cancel")[0], 409)
        self.assertFalse((self.service.data_root / "jobs" / job_id / "package.zip").exists())
        self.assertEqual(self.api.call("DELETE", f"/v1/jobs/{job_id}")[0], 200)

    def test_fifo_one_at_a_time_and_cancel_while_queued(self):
        first = self.submit("fake slow")
        second = self.submit("fake ok")
        self.wait_state(first, "training")
        status, health, _ = self.api.call("GET", "/v1/health")
        self.assertEqual((health["busy"], health["queued"]), (True, 1))
        status, job, _ = self.api.call("GET", f"/v1/jobs/{second}")
        self.assertEqual((job["state"], job["queuePosition"]), ("queued", 1))
        status, body, _ = self.api.call("POST", f"/v1/jobs/{second}/cancel")
        self.assertEqual((status, body["state"]), (202, "cancelled"))
        self.api.call("POST", f"/v1/jobs/{first}/cancel")
        self.wait_state(first, "cancelled")
        third = self.submit("fake ok")
        self.assertEqual(self.wait_state(third, "done", "failed")["state"], "done")
        self.assertEqual(self.api.call("GET", f"/v1/jobs/{second}")[1]["state"], "cancelled")

    def test_pause_lease_holds_training_and_the_watchdog(self):
        job_id = self.submit("fake slow")
        self.wait_state(job_id, "training")
        status, body, _ = self.api.call("PUT", "/v1/inspecting", {"inspecting": True, "ttlSeconds": 7})
        self.assertEqual((status, body["inspecting"]), (200, True))
        paused = self.wait(job_id, lambda j: j["paused"], timeout=5)
        self.assertEqual(paused["pauseReason"], "inspecting")
        progress_at_pause = paused["progress"]
        time.sleep(3.5)  # longer than the 3 s watchdog: it must wait while the lease is live
        status, job, _ = self.api.call("GET", f"/v1/jobs/{job_id}")
        self.assertEqual(job["state"], "training")
        self.assertTrue(job["paused"])
        self.assertEqual(job["progress"], progress_at_pause)
        job = self.wait(job_id, lambda j: not j["paused"], timeout=10)
        job = self.wait_state(job_id, "done", "failed", timeout=30)
        self.assertEqual(job["state"], "done", job.get("error"))
        events = [json.loads(line)["event"] for line in
                  (self.service.data_root / "jobs" / job_id / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertIn("paused", events)
        self.assertIn("resumed", events)
        status, body, _ = self.api.call("PUT", "/v1/inspecting", {"inspecting": False})
        self.assertEqual((status, body["inspecting"]), (200, False))

    def test_watchdog_stops_a_silent_worker(self):
        job_id = self.submit("fake hang")
        job = self.wait_state(job_id, "failed", "done", timeout=20)
        self.assertEqual(job["state"], "failed")
        self.assertIn("no progress", job["error"])

    def test_worker_that_dies_fails_the_job(self):
        job_id = self.submit("fake crash")
        job = self.wait_state(job_id, "failed", "done", timeout=20)
        self.assertIn("exit code 3", job["error"])


class RestartTests(unittest.TestCase):
    def test_unfinished_jobs_are_marked_failed(self):
        tmp = temp_dir()
        try:
            jobs = tmp / "root" / "jobs"
            for job_id, state in (("20260101-000000-aaaa", "training"), ("20260101-000001-bbbb", "queued"),
                                  ("20260101-000002-cccc", "done")):
                (jobs / job_id / "work").mkdir(parents=True)
                write_json(jobs / job_id / "state.json", {"id": job_id, "state": state, "createdUtc": "x"})
            manager = JobManager(tmp / "root", tmp / "weights", log=lambda m: None)
            manager.start()
            try:
                a = read_json(jobs / "20260101-000000-aaaa" / "state.json")
                b = read_json(jobs / "20260101-000001-bbbb" / "state.json")
                c = read_json(jobs / "20260101-000002-cccc" / "state.json")
                self.assertEqual((a["state"], a["error"]), ("failed", "service restarted"))
                self.assertEqual((b["state"], b["error"]), ("failed", "service restarted"))
                self.assertEqual(c["state"], "done")
                self.assertFalse((jobs / "20260101-000000-aaaa" / "work").exists())
                self.assertEqual(len(manager.list()), 3)
            finally:
                manager.stop()
        finally:
            remove(tmp)


if __name__ == "__main__":
    unittest.main()
