"""Readiness (docs/CONTRACT.md, section 2, Readiness) with stand-in probes: no GPU, PyTorch or nvidia-smi needed.

Covers the checks themselves (readiness.collect), the nvidia-smi parser, the package pins per PyTorch variant, the
doctor agreeing with health, and the service: checking, ready, not ready, the 503, a re-check, the require-GPU rules
and a machine that stops being ready just before a job starts.
"""
import contextlib
import io
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from dys_trainer import doctor, readiness
from dys_trainer.common import read_json
from dys_trainer.samples import generate_dataset
from dys_trainer.server import Service, make_server

from .helpers import TRAINER_DIR, remove, temp_dir
from .test_api import FAKE, Client, ready_result

GPU_OK = {"cudaAvailable": True, "usable": True, "reason": None, "gpu": "NVIDIA RTX A2000 12GB", "torch": "2.6.0+cu124",
          "torchError": None, "torchCuda": "12.4", "capability": "8.6", "onnxruntime": "1.24.4",
          "onnxruntimeProviders": ["CPUExecutionProvider"], "onnxruntimeError": None}
GPU_LOST = dict(GPU_OK, cudaAvailable=False, usable=False, gpu=None, capability=None,
                reason="torch.cuda.is_available() is False (CUDA initialization: GPU is lost)")
CPU_BUILD = dict(GPU_OK, cudaAvailable=False, usable=False, gpu=None, capability=None, torch="2.6.0+cpu",
                 torchCuda=None, reason="this PyTorch build has no CUDA support (CPU-only build)")
SMI_OK = {"status": "ok", "gpus": [{"name": "NVIDIA RTX A2000 12GB", "driver": "553.24", "capability": "8.6"}],
          "message": None}
SMI_MISSING = {"status": "missing", "gpus": [], "message": "nvidia-smi is not installed (no NVIDIA driver)"}
SMI_LOST = readiness.parse_nvidia_smi("Unable to determine the device handle for GPU0000:01:00.0: GPU is lost.  "
                                      "Reboot the system to recover this GPU", 15)


def packages_ok():
    return [readiness.check(readiness.OK, "package torch", "2.6.0+cu124")]


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("dys-ready-")
        self.weights = self.tmp / "weights"
        self.weights.mkdir()
        for name in ("yolo26n-cls.pt", "yolo26n-seg.pt", "yolo26n.pt"):
            (self.weights / name).write_bytes(b"stand-in")
        self.root = self.tmp / "root"

    def tearDown(self):
        remove(self.tmp)

    def collect(self, probe=GPU_OK, smi=SMI_OK, require_gpu=False, packages=packages_ok, weights=None, root=None):
        return readiness.collect(root or self.root, weights or self.weights, require_gpu=require_gpu,
                                 probe=lambda: dict(probe), smi=lambda: dict(smi), packages=packages)

    def codes(self, result, key="problems"):
        return [p["code"] for p in result[key]]

    def test_ready_with_a_gpu(self):
        r = self.collect()
        self.assertTrue(r["ready"], r["problems"])
        self.assertEqual(r["problems"], [])
        self.assertEqual(r["gpu"], {"usable": True, "name": "NVIDIA RTX A2000 12GB", "capability": "8.6",
                                    "driver": "553.24", "torchCuda": "12.4", "reason": None})
        self.assertEqual(r["device"]["gpu"], "NVIDIA RTX A2000 12GB")
        self.assertRegex(r["checkedUtc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertIn("weights_partial", self.codes(r, "warnings"))  # s and m sizes are not there

    def test_gpu_name_and_capability_come_from_nvidia_smi_when_torch_cannot_tell(self):
        r = self.collect(probe=GPU_LOST)
        self.assertEqual((r["gpu"]["name"], r["gpu"]["capability"], r["gpu"]["driver"]),
                         ("NVIDIA RTX A2000 12GB", "8.6", "553.24"))
        self.assertFalse(r["gpu"]["usable"])
        self.assertIn("GPU is lost", r["gpu"]["reason"])

    def test_no_gpu_is_a_warning_unless_one_is_required(self):
        r = self.collect(probe=CPU_BUILD)
        self.assertTrue(r["ready"])
        self.assertIn("gpu", self.codes(r, "warnings"))
        message = next(w["message"] for w in r["warnings"] if w["code"] == "gpu")
        self.assertIn("CPU build", message)  # nvidia-smi sees a GPU, PyTorch is the CPU build: says what to do
        r = self.collect(probe=CPU_BUILD, require_gpu=True)
        self.assertFalse(r["ready"])
        self.assertEqual(self.codes(r), ["gpu_required"])
        self.assertTrue(r["requireGpu"])
        self.assertTrue(r["problems"][0]["message"].startswith("A GPU is required here, but PyTorch cannot use it"))

    def test_gpu_lost_and_no_driver(self):
        r = self.collect(probe=GPU_LOST, smi=SMI_LOST, require_gpu=True)
        self.assertEqual(self.codes(r), ["gpu_required"])
        self.assertIn("Reboot", r["problems"][0]["message"])
        self.assertIn("nvidia_smi", self.codes(r, "warnings"))
        cpu_only = dict(CPU_BUILD, torch="2.6.0+cpu")
        r = self.collect(probe=cpu_only, smi=SMI_MISSING)
        self.assertTrue(r["ready"])
        self.assertNotIn("nvidia_smi", self.codes(r, "warnings"))  # no driver on a CPU machine is fine
        r = self.collect(probe=cpu_only, smi=SMI_MISSING, require_gpu=True)
        self.assertIn("No NVIDIA driver", r["problems"][0]["message"])

    def test_torch_and_onnxruntime_that_do_not_import(self):
        broken = dict(GPU_OK, torch=None, torchError="ImportError: DLL load failed", usable=False,
                      onnxruntime=None, onnxruntimeError="ModuleNotFoundError: No module named 'onnxruntime'")
        r = self.collect(probe=broken)
        self.assertFalse(r["ready"])
        self.assertEqual(self.codes(r)[:2], ["torch", "onnxruntime"])
        r = self.collect(probe={"probeFailed": True, "usable": False, "reason": "did not finish within 180 s"})
        self.assertEqual(self.codes(r), ["torch"])
        r = self.collect(probe=dict(GPU_OK, onnxruntimeProviders=["DmlExecutionProvider"]))
        self.assertEqual(self.codes(r), ["onnxruntime"])

    def test_weights(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        r = self.collect(weights=empty)
        self.assertEqual(self.codes(r), ["weights_missing"])
        r = self.collect(weights=self.tmp / "nowhere")
        self.assertEqual(self.codes(r), ["weights_missing"])
        for name in ("yolo26n-seg.pt", "yolo26n.pt"):
            (self.weights / name).unlink()
        r = self.collect()
        self.assertTrue(r["ready"])
        self.assertIn("No base weights for segment", " ".join(w["message"] for w in r["warnings"]))

    def test_data_root(self):
        blocker = self.tmp / "a-file"
        blocker.write_text("x", encoding="utf-8")
        r = self.collect(root=blocker / "root")
        self.assertEqual(self.codes(r), ["data_root"])
        self.assertIn("not writable", r["problems"][0]["message"])
        low = readiness.check_data_root(self.root, min_free_gb=1e9)
        self.assertEqual((low[0]["status"], low[0]["code"]), ("fail", "data_root"))
        self.assertIn("at least", low[0]["message"])

    def test_packages_problem(self):
        def bad():
            return [readiness.check(readiness.FAIL, "package torch", "torch 2.6.0+cpu is installed, but the cu124 "
                                                                     "lock pins 2.6.0+cu124.", "packages")]
        r = self.collect(packages=bad)
        self.assertEqual(self.codes(r), ["packages"])


class NvidiaSmiTests(unittest.TestCase):
    def test_samples(self):
        r = readiness.parse_nvidia_smi("NVIDIA RTX A2000 12GB, 553.24, 8.6\n", 0)
        self.assertEqual((r["status"], r["gpus"]), ("ok", [{"name": "NVIDIA RTX A2000 12GB", "driver": "553.24",
                                                            "capability": "8.6"}]))
        r = readiness.parse_nvidia_smi("NVIDIA GeForce RTX 5090, 576.80, 12.0\nNVIDIA T400, 576.80, 7.5\n", 0)
        self.assertEqual([g["capability"] for g in r["gpus"]], ["12.0", "7.5"])
        self.assertEqual(SMI_LOST["status"], "lost")
        self.assertEqual(readiness.parse_nvidia_smi("No devices were found\n", 6)["status"], "nodevice")
        r = readiness.parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA "
                                       "driver. Make sure that the latest NVIDIA driver is installed and running.", 9)
        self.assertEqual(r["status"], "nodriver")
        self.assertEqual(readiness.parse_nvidia_smi("Field \"compute_cap\" is not a valid field to query.", 2)["status"],
                         "error")

    def test_missing(self):
        with mock.patch.object(readiness, "find_nvidia_smi", return_value=None):
            self.assertEqual(readiness.query_nvidia_smi()["status"], "missing")


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("dys-pins-")
        (self.tmp / "requirements").mkdir()
        (self.tmp / "requirements.txt").write_text("torch==2.6.0\nnumpy==2.4.6\n", encoding="utf-8")
        (self.tmp / "requirements" / "common.txt").write_text("# shared\nnumpy==2.4.6\ncolorama==0.4.6\n",
                                                              encoding="utf-8")
        for variant, torch in (("cu124", "2.6.0+cu124"), ("cpu", "2.6.0+cpu"), ("cu128", "2.7.1+cu128")):
            (self.tmp / "requirements" / f"{variant}.txt").write_text(
                f"torch=={torch}\n-r common.txt\n", encoding="utf-8")
        self.versions = {"torch": "2.6.0+cu124", "numpy": "2.4.6", "colorama": "0.4.6"}

    def tearDown(self):
        remove(self.tmp)

    def run_check(self, **versions):
        table = dict(self.versions, **versions)
        return readiness.check_packages(self.tmp, version_of=lambda n: table.get(n))

    def statuses(self, checks):
        return {c["check"]: c["status"] for c in checks}

    def test_variant_from_the_installed_torch(self):
        out = self.run_check()
        self.assertEqual(self.statuses(out)["package torch"], "ok")
        self.assertIn("cu124", out[0]["message"])

    def test_the_installer_record_wins_and_a_wrong_build_is_a_problem(self):
        (self.tmp / readiness.VARIANT_FILE).write_text("cu124\n", encoding="utf-8")
        out = self.run_check(torch="2.6.0+cpu")
        torch = next(c for c in out if c["check"] == "package torch")
        self.assertEqual((torch["status"], torch["code"]), ("fail", "packages"))
        self.assertIn("2.6.0+cpu", torch["message"])
        self.assertIn("2.6.0+cu124", torch["message"])
        (self.tmp / readiness.VARIANT_FILE).write_text("cu999\n", encoding="utf-8")
        out = self.run_check()
        self.assertEqual((out[0]["status"], out[0]["code"]), ("fail", "packages"))

    def test_missing_direct_package_fails_and_other_differences_warn(self):
        out = self.run_check(numpy=None, colorama="0.4.5")
        self.assertEqual(self.statuses(out)["package numpy"], "fail")
        other = next(c for c in out if c["check"] == "other packages")
        self.assertEqual((other["status"], other["code"]), ("warn", "packages_other"))
        self.assertIn("colorama 0.4.5", other["message"])

    def test_without_a_build_label_requirements_txt_is_used(self):
        out = self.run_check(torch="2.6.0")
        self.assertEqual(self.statuses(out)["package torch"], "ok")
        self.assertIn("requirements.txt", out[0]["message"])

    def test_repository_locks_are_consistent(self):
        req = TRAINER_DIR / "requirements"
        direct = readiness.direct_names(TRAINER_DIR)
        for variant in readiness.VARIANTS:
            pins = readiness.read_lock(req / f"{variant}.txt")
            for name in direct:
                self.assertIn(name, pins, f"{variant}.txt has no pin for {name}")
            self.assertTrue(pins["torch"].endswith("+" + variant), pins["torch"])
            self.assertTrue(pins["torchvision"].endswith("+" + variant), pins["torchvision"])
        common = readiness.read_lock(req / "common.txt")
        for name in ("torch", "torchvision", "sympy"):
            self.assertNotIn(name, common)
        self.assertIn("NOT YET TESTED ON A GPU", (req / "cu128.txt").read_text(encoding="utf-8"))


class DoctorAgreesWithHealthTests(unittest.TestCase):
    def test_same_problems(self):
        tmp = temp_dir("dys-doctor-")
        try:
            weights = tmp / "weights"
            weights.mkdir()
            (weights / "yolo26n-cls.pt").write_bytes(b"stand-in")
            report = tmp / "doctor.json"
            with mock.patch.object(readiness, "probe_environment", return_value=dict(CPU_BUILD)), \
                    mock.patch.object(readiness, "query_nvidia_smi", return_value=dict(SMI_OK)), \
                    mock.patch.object(readiness, "check_packages", packages_ok), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                code = doctor.run_doctor(tmp / "root", weights, require_gpu=True, report=report)
                health = readiness.collect(tmp / "root", weights, require_gpu=True)
            doc = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(code, 1)
            self.assertIn("[FAIL] GPU", out.getvalue())
            self.assertIn("RESULT: problems found", out.getvalue())
            self.assertEqual(doc["problems"], health["problems"])
            self.assertEqual([p["code"] for p in doc["problems"]], ["gpu_required"])
            self.assertFalse(doc["ready"])
            with mock.patch.object(readiness, "probe_environment", return_value=dict(GPU_OK)), \
                    mock.patch.object(readiness, "query_nvidia_smi", return_value=dict(SMI_OK)), \
                    mock.patch.object(readiness, "check_packages", packages_ok), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(doctor.run_doctor(tmp / "root", weights, require_gpu=True), 0)
            self.assertIn("RESULT: ready", out.getvalue())
        finally:
            remove(tmp)


class ReadinessStateTests(unittest.TestCase):
    def test_checking_then_result_and_a_broken_check(self):
        gate = threading.Event()

        def slow():
            gate.wait(10)
            return ready_result()
        state = readiness.Readiness(slow)
        state.start()
        snap = state.snapshot()
        self.assertEqual((snap["ready"], snap["checking"], snap["checkedUtc"]), (False, True, None))
        self.assertEqual([p["code"] for p in snap["problems"]], ["checking"])
        gate.set()
        self.assertTrue(state.run()["ready"])  # joins the running check
        self.assertFalse(state.snapshot()["checking"])

        def broken():
            raise RuntimeError("boom")
        state = readiness.Readiness(broken)
        result = state.run()
        self.assertFalse(result["ready"])
        self.assertEqual(result["problems"][0]["code"], "internal")
        self.assertIn("boom", state.snapshot()["problems"][0]["message"])

    def test_concurrent_checks_share_one_run(self):
        calls = []
        gate = threading.Event()

        def counted():
            calls.append(1)
            gate.wait(10)
            return ready_result()
        state = readiness.Readiness(counted)
        results = []
        threads = [threading.Thread(target=lambda: results.append(state.run())) for _ in range(4)]
        for t in threads:
            t.start()
        time.sleep(0.2)
        gate.set()
        for t in threads:
            t.join(10)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 4)


class ServiceReadinessTests(unittest.TestCase):
    """The HTTP side, with a stand-in check the test controls and the stand-in worker."""

    def setUp(self):
        self.tmp = temp_dir("dys-svc-")
        self.weights = self.tmp / "weights"
        self.weights.mkdir()
        (self.weights / "yolo26n-cls.pt").write_bytes(b"stand-in weights")
        self.ds = generate_dataset(self.tmp / "ds", per_class=4, size_range=(30, 50), long_every=0)
        self.results = []      # what the next checks return, in order; the last one repeats
        self.calls = 0
        self.gate = threading.Event()
        self.gate.set()
        self.server = None

    def tearDown(self):
        self.gate.set()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.service.stop()
        remove(self.tmp)

    def checker(self):
        self.gate.wait(10)
        self.calls += 1
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]

    def start(self, *results, require_gpu=False, wait=True):
        self.results = list(results)
        self.service = Service(self.tmp / "root", self.weights, watchdog_minutes=1,
                               worker_command=lambda d: [sys.executable, FAKE, str(d)], log=lambda m: None,
                               require_gpu=require_gpu, checker=self.checker)
        self.service.jobs.poll = 0.1
        self.service.start()
        if wait:
            self.service.readiness.wait(10)
        self.server = make_server(self.service, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        self.api = Client(f"http://127.0.0.1:{self.server.server_address[1]}")

    def body(self, **settings):
        return {"model": "fake ok", "task": "classify", "baseModel": "yolo26n-cls.pt", "settings": settings,
                "dataset": {"path": str(Path(self.ds["path"]).resolve()), "sha256": self.ds["sha256"]}}

    def jobs_on_disk(self):
        folder = self.service.data_root / "jobs"
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []

    def wait_state(self, job_id, *states, timeout=30):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            job = self.api.call("GET", f"/v1/jobs/{job_id}")[1]
            if job["state"] in states:
                return job
            time.sleep(0.05)
        self.fail(f"job {job_id} stayed {job['state']}")

    def test_checking_answers_at_once_and_refuses_jobs(self):
        self.gate.clear()
        self.start(ready_result(), wait=False)
        status, health, _ = self.api.call("GET", "/v1/health")
        self.assertEqual(status, 200)
        self.assertEqual((health["ok"], health["ready"], health["checking"]), (True, False, True))
        self.assertEqual([p["code"] for p in health["problems"]], ["checking"])
        for key in ("busy", "queued", "checkedUtc", "requireGpu", "gpu", "warnings"):
            self.assertIn(key, health)
        status, body, headers = self.api.call("POST", "/v1/jobs", self.body())
        self.assertEqual((status, body["code"]), (503, "not_ready"))
        self.assertEqual([p["code"] for p in body["problems"]], ["checking"])
        self.assertEqual(headers.get("Retry-After"), "10")
        self.assertEqual(self.jobs_on_disk(), [])
        self.gate.set()
        self.service.readiness.wait(10)
        status, health, _ = self.api.call("GET", "/v1/health")
        self.assertEqual((health["ready"], health["checking"], health["problems"]), (True, False, []))
        self.assertEqual(health["checkedUtc"], "2026-12-26T08:00:00Z")

    def test_not_ready_gives_503_with_the_problems_and_queues_nothing(self):
        problem = {"code": "weights_missing", "message": "No base weights at all in the weights folder."}
        self.start(ready_result(ready=False, problems=[problem]))
        status, health, _ = self.api.call("GET", "/v1/health")
        self.assertEqual((health["ready"], health["problems"]), (False, [problem]))
        status, body, headers = self.api.call("POST", "/v1/jobs", self.body())
        self.assertEqual(status, 503)
        self.assertEqual((body["code"], body["problems"]), ("not_ready", [problem]))
        self.assertIn("No base weights", body["error"])
        self.assertIsNone(headers.get("Retry-After"))
        self.assertEqual(self.jobs_on_disk(), [])
        self.assertEqual(self.api.call("GET", "/v1/jobs")[1]["jobs"], [])
        self.assertEqual(self.api.call("GET", "/v1/health")[1]["queued"], 0)

    def test_recheck_runs_the_checks_again(self):
        problem = {"code": "data_root", "message": "Only 1.0 GB free."}
        self.start(ready_result(ready=False, problems=[problem]), ready_result())
        self.assertEqual(self.calls, 1)
        self.assertFalse(self.api.call("GET", "/v1/health")[1]["ready"])
        status, health, _ = self.api.call("POST", "/v1/health/check")
        self.assertEqual(status, 200)
        self.assertEqual(self.calls, 2)
        self.assertEqual((health["ready"], health["checking"], health["problems"]), (True, False, []))
        self.assertTrue(self.api.call("GET", "/v1/health")[1]["ready"])
        self.assertEqual(self.api.call("GET", "/v1/health/check")[0], 405)
        status, job, _ = self.api.call("POST", "/v1/jobs", self.body())
        self.assertEqual(status, 202, job)
        self.assertEqual(self.wait_state(job["id"], "done", "failed")["state"], "done")

    def test_require_gpu(self):
        gpu_ready = ready_result(requireGpu=True, warnings=[],
                                 gpu={"usable": True, "name": "Stand-in GPU", "capability": "8.6", "driver": "553.24",
                                      "torchCuda": "12.4", "reason": None},
                                 device={"cudaAvailable": True, "usable": True, "reason": None, "gpu": "Stand-in GPU"})
        self.start(gpu_ready, require_gpu=True)
        status, info, _ = self.api.call("GET", "/v1/info")
        self.assertTrue(info["requireGpu"])
        self.assertNotIn("cpu", info["settings"]["device"]["allowed"])
        self.assertEqual(info["settings"]["cpuFallback"], {"default": False, "forced": True})
        self.assertEqual(info["device"]["gpu"], "Stand-in GPU")
        health = self.api.call("GET", "/v1/health")[1]
        self.assertTrue(health["requireGpu"])
        self.assertEqual(health["gpu"]["name"], "Stand-in GPU")
        status, body, _ = self.api.call("POST", "/v1/jobs", self.body(device="cpu"))
        self.assertEqual((status, body["code"]), (400, "gpu_required"))
        self.assertIn("settings.device", body["error"])
        self.assertEqual(self.jobs_on_disk(), [])
        status, job, _ = self.api.call("POST", "/v1/jobs", self.body(device="auto", cpuFallback=True))
        self.assertEqual(status, 202, job)
        request = read_json(self.service.data_root / "jobs" / job["id"] / "request.json")
        self.assertEqual((request["settings"]["device"], request["settings"]["cpuFallback"], request["requireGpu"]),
                         ("auto", False, True))
        self.wait_state(job["id"], "done", "failed")

    def test_require_gpu_without_a_gpu_is_not_ready(self):
        problem = {"code": "gpu_required", "message": "A GPU is required here, but PyTorch cannot use it: GPU is lost."}
        self.start(ready_result(ready=False, requireGpu=True, problems=[problem]), require_gpu=True)
        health = self.api.call("GET", "/v1/health")[1]
        self.assertEqual((health["ready"], health["requireGpu"], health["problems"]), (False, True, [problem]))
        status, body, _ = self.api.call("POST", "/v1/jobs", self.body())
        self.assertEqual((status, body["code"], body["problems"]), (503, "not_ready", [problem]))

    def test_a_job_fails_when_the_check_just_before_it_fails(self):
        problem = {"code": "gpu_required", "message": "A GPU is required here, but PyTorch cannot use it: GPU is lost."}
        self.start(ready_result(), ready_result(ready=False, problems=[problem]))
        status, job, _ = self.api.call("POST", "/v1/jobs", self.body())
        self.assertEqual(status, 202, job)
        done = self.wait_state(job["id"], "failed", "done")
        self.assertEqual(done["state"], "failed")
        self.assertTrue(done["error"].startswith("not started: this machine is not ready to train"), done["error"])
        self.assertIn("GPU is lost", done["error"])
        self.assertEqual(done["problems"], [problem])
        self.assertIsNone(done["startedUtc"])
        self.assertFalse(any("fake worker" in line for line in done["logTail"]))  # the worker never ran
        self.assertEqual(self.calls, 2)
        health = self.api.call("GET", "/v1/health")[1]
        self.assertEqual((health["ready"], health["busy"]), (False, False))
        self.assertEqual(self.api.call("POST", "/v1/jobs", self.body())[0], 503)


if __name__ == "__main__":
    unittest.main()
