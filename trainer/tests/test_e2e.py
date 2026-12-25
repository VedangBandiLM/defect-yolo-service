"""End to end: a real training job through the HTTP API, on the CPU, with the real worker.

Needs base weights in $DYS_TEST_WEIGHTS (or $DYS_WEIGHTS_DIR); each test is skipped when its weights are missing.
Classify runs by default. Segment and detect take longer and run when DYS_E2E_ALL=1.
"""
import hashlib
import io
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from dys_trainer.dataset import load_dataset
from dys_trainer.engine import Engine
from dys_trainer.imageio import decode_grey
from dys_trainer.samples import generate_dataset
from dys_trainer.server import Service, make_server

from .helpers import remove, temp_dir, weights_dir

WEIGHTS = weights_dir()
ALL = os.environ.get("DYS_E2E_ALL") == "1"

MANIFEST_TOP = {"schemaVersion", "name", "task", "purpose", "architecture", "classNames", "model", "preprocess",
                "decision", "dataset", "training", "packages", "createdUtc", "notes", "package"}
MANIFEST_MODEL = {"file", "sha256", "sizeBytes", "opset", "inputs", "outputs", "outputIsProbability", "segFormat",
                  "maskChannels", "detFormat"}
MANIFEST_PREPROCESS = {"version", "mode", "tileSize", "overlap", "maxTiles", "padMode", "padValue", "resize",
                       "channels", "divisor", "mean", "std", "tileAggregation"}
MANIFEST_DECISION = {"minConfidence", "minMargin", "segScoreThreshold", "segNmsIou", "segMaskThreshold"}


def has_weights(name: str) -> bool:
    return WEIGHTS is not None and (WEIGHTS / name).is_file()


def call(base: str, method: str, path: str, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            payload, status, ctype = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        payload, status, ctype = e.read(), e.code, e.headers.get("Content-Type", "")
    return status, (json.loads(payload) if ctype.startswith("application/json") else payload)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if WEIGHTS is None:
            raise unittest.SkipTest("no weights folder: set DYS_TEST_WEIGHTS to run the end-to-end tests")
        cls.tmp = temp_dir("dys-e2e-")
        cls.service = Service(cls.tmp / "root", WEIGHTS, watchdog_minutes=10, log=lambda m: None)
        cls.service.start()
        ready = cls.service.readiness.wait(300)  # the real checks: packages, PyTorch, GPU, weights, data root
        if not ready or not ready["ready"]:
            cls.service.stop()
            remove(cls.tmp)
            raise unittest.SkipTest("this machine is not ready to train: " + "; ".join(
                p["message"] for p in (ready or {}).get("problems", [{"message": "the check did not finish"}])))
        cls.server = make_server(cls.service, "127.0.0.1", 0)
        threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.service.stop()
        remove(cls.tmp)

    def run_job(self, task: str, base_model: str, settings: dict, **dataset_args) -> tuple[dict, Path, dict]:
        ds = generate_dataset(self.tmp / f"ds-{task}", **dataset_args)
        body = {"model": f"e2e {task}", "task": task, "baseModel": base_model, "settings": settings,
                "dataset": {"path": str(Path(ds["path"]).resolve()), "sha256": ds["sha256"]}, "requestedBy": "e2e"}
        started = time.monotonic()
        status, job = call(self.base, "POST", "/v1/jobs", body)
        self.assertEqual(status, 202, job)
        job_id = job["id"]
        deadline = started + 900
        while time.monotonic() < deadline:
            status, job = call(self.base, "GET", f"/v1/jobs/{job_id}")
            if job["state"] in ("done", "failed", "cancelled"):
                break
            time.sleep(0.5)
        seconds = time.monotonic() - started
        sys.stderr.write(f"\n  e2e {task} {base_model}: {job['state']} in {seconds:.1f} s\n")
        self.assertEqual(job["state"], "done", f"{job.get('error')}\n" + "\n".join(job.get("logTail", [])))
        status, data = call(self.base, "GET", f"/v1/jobs/{job_id}/package")
        self.assertEqual(status, 200)
        out = self.tmp / f"pkg-{task}"
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            self.assertFalse([n for n in names if n.endswith((".pt", ".pth", ".yaml"))], names)
            zf.extractall(out)
        return job, out, ds

    def check_package(self, task: str, pkg: Path, ds: dict, base_model: str, settings: dict) -> tuple[dict, dict]:
        for name in ("manifest.json", "model.onnx", "report.json", "check.json"):
            self.assertTrue((pkg / name).is_file(), name)
        manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
        report = json.loads((pkg / "report.json").read_text(encoding="utf-8"))
        check = json.loads((pkg / "check.json").read_text(encoding="utf-8"))
        onnx_sha = hashlib.sha256((pkg / "model.onnx").read_bytes()).hexdigest()

        self.assertLessEqual(MANIFEST_TOP, set(manifest))
        self.assertLessEqual(MANIFEST_MODEL, set(manifest["model"]))
        self.assertLessEqual(MANIFEST_PREPROCESS, set(manifest["preprocess"]))
        self.assertLessEqual(MANIFEST_DECISION, set(manifest["decision"]))
        self.assertEqual((manifest["schemaVersion"], manifest["task"], manifest["purpose"]), (1, task, "trained"))
        self.assertEqual(manifest["model"]["file"], "model.onnx")
        self.assertEqual(manifest["model"]["sha256"], onnx_sha)
        self.assertEqual(manifest["model"]["sizeBytes"], (pkg / "model.onnx").stat().st_size)
        self.assertEqual(manifest["preprocess"]["tileSize"], settings["tileSize"])
        self.assertEqual((manifest["decision"]["minConfidence"], manifest["decision"]["minMargin"]), (0.5, 0.1))
        package = manifest["package"]
        self.assertEqual(package["format"], "dys-package-1")
        self.assertEqual(package["datasetSha256"], ds["sha256"])
        self.assertEqual(package["baseModel"], base_model)
        self.assertEqual(package["settings"]["epochs"], settings["epochs"])
        self.assertEqual(set(package["trainer"]), {"version", "python", "ultralytics", "torch"})

        dataset = load_dataset(Path(ds["path"]), ds["sha256"], task)
        self.assertEqual(manifest["classNames"], [c.name for c in dataset.job_classes(task)])
        test_items = [it for it in dataset.job_items(task) if it.split == "test"]
        self.assertGreater(len(test_items), 0)

        self.assertEqual((report["format"], report["task"]), ("dys-report-1", task))
        self.assertEqual(report["classNames"], manifest["classNames"])
        self.assertEqual(report["splits"]["test"], len(test_items))
        self.assertEqual(set(report["skipped"]), {"noMask", "classificationOnly"})
        self.assertEqual(report["test"]["items"], len(test_items))
        for key in ("accuracy", "macroF1"):
            self.assertGreaterEqual(report["test"][key], 0.0)
            self.assertLessEqual(report["test"][key], 1.0)
        labels, matrix = report["test"]["confusion"]["labels"], report["test"]["confusion"]["matrix"]
        self.assertEqual(len(matrix), len(labels))
        self.assertEqual(sum(map(sum, matrix)), len(test_items))
        self.assertEqual(report["training"]["device"], "cpu")
        self.assertGreaterEqual(report["training"]["epochsRun"], 1)

        self.assertEqual((check["format"], check["onnxSha256"]), ("dys-check-1", onnx_sha))
        self.assertEqual([c["id"] for c in check["items"]], [it.id for it in test_items])
        engine = Engine(pkg / "model.onnx", manifest)
        for entry, item in zip(check["items"], test_items):
            path = pkg / entry["file"]
            self.assertTrue(path.is_file(), entry["file"])
            self.assertEqual(path.read_bytes(), item.path.read_bytes())
            self.assertIn(entry["status"], ("ok", "uncertain", "nothing_found"))
            self.assertEqual(len(entry["scores"]), len(manifest["classNames"]))
            if task == "classify":
                self.assertEqual(entry["regions"], [])
            # the package's check answers are what the engine answers from the package alone
            again = engine.infer(decode_grey(path.read_bytes()))
            self.assertEqual(again.status, entry["status"])
            self.assertAlmostEqual(again.confidence, entry["confidence"], places=6)
            self.assertEqual(len(again.regions), len(entry["regions"]))
            for r, e in zip(again.regions, entry["regions"]):
                self.assertEqual(r.to_json()["class"], e["class"])
                for a, b in zip(r.to_json()["box"], e["box"]):
                    self.assertAlmostEqual(a, b, places=3)
        return manifest, report

    @unittest.skipUnless(has_weights("yolo26n-cls.pt"), "yolo26n-cls.pt is not in the weights folder")
    def test_classify_on_cpu(self):
        settings = {"trainingMode": "quick", "epochs": 2, "batch": 16, "tileSize": 160, "device": "auto"}
        job, pkg, ds = self.run_job("classify", "yolo26n-cls.pt", settings, per_class=12, size_range=(80, 240),
                                    jpeg_every=4)
        manifest, report = self.check_package("classify", pkg, ds, "yolo26n-cls.pt", settings)
        self.assertEqual(report["training"]["frozenLayers"], 8)
        self.assertIsNone(report["boxes"])
        self.assertEqual(len(job["history"]), report["training"]["epochsRun"])

    @unittest.skipUnless(ALL and has_weights("yolo26n-seg.pt"), "set DYS_E2E_ALL=1 (and have yolo26n-seg.pt)")
    def test_segment_on_cpu(self):
        settings = {"trainingMode": "full", "epochs": 3, "batch": 16, "tileSize": 160, "device": "cpu"}
        job, pkg, ds = self.run_job("segment", "yolo26n-seg.pt", settings, per_class=10, size_range=(96, 220))
        manifest, report = self.check_package("segment", pkg, ds, "yolo26n-seg.pt", settings)
        self.assertEqual(manifest["model"]["segFormat"] in ("raw", "end2end"), True)
        self.assertLessEqual({"map50", "map50_95", "precision", "recall", "perClassAp50"}, set(report["boxes"]))

    @unittest.skipUnless(ALL and has_weights("yolo26n.pt"), "set DYS_E2E_ALL=1 (and have yolo26n.pt)")
    def test_detect_on_cpu(self):
        settings = {"trainingMode": "full", "epochs": 3, "batch": 16, "tileSize": 160, "device": "cpu"}
        job, pkg, ds = self.run_job("detect", "yolo26n.pt", settings, per_class=10, size_range=(96, 220))
        manifest, report = self.check_package("detect", pkg, ds, "yolo26n.pt", settings)
        self.assertIn(manifest["model"]["detFormat"], ("raw", "end2end"))
        self.assertLessEqual({"map50", "map50_95", "precision", "recall", "perClassAp50"}, set(report["boxes"]))


if __name__ == "__main__":
    unittest.main()
