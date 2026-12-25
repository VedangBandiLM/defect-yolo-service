"""Settings and request validation against the /v1/info ranges: every error names the field."""
import unittest
from pathlib import Path

from dys_trainer.samples import generate_dataset
from dys_trainer.settings import (FieldError, base_models, describe, size_of, validate_request,
                                  validate_settings)

from .helpers import remove, temp_dir


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        s = validate_settings(None)
        self.assertEqual(s, {"trainingMode": "quick", "epochs": 40, "patience": 15, "batch": 32, "seed": 0,
                             "tileSize": 320, "device": "auto", "cpuFallback": True,
                             "augment": {"fliplr": 0.5, "flipud": 0.5, "hsv_v": 0.2}})

    def test_unknown_keys_ignored_and_values_kept(self):
        s = validate_settings({"epochs": 3, "device": 0, "augment": {"fliplr": 0}, "other": 1, "watchdogMinutes": 5})
        self.assertEqual(s["epochs"], 3)
        self.assertEqual(s["device"], "0")
        self.assertEqual(s["augment"]["fliplr"], 0.0)
        self.assertEqual(s["watchdogMinutes"], 5.0)
        self.assertNotIn("other", s)

    def test_each_bad_value_names_its_field(self):
        cases = [
            ({"epochs": 0}, "settings.epochs"), ({"epochs": 301}, "settings.epochs"),
            ({"epochs": 1.5}, "settings.epochs"), ({"epochs": True}, "settings.epochs"),
            ({"epochs": "5"}, "settings.epochs"), ({"patience": -1}, "settings.patience"),
            ({"batch": 0}, "settings.batch"), ({"batch": 257}, "settings.batch"),
            ({"seed": -1}, "settings.seed"), ({"tileSize": 300}, "settings.tileSize"),
            ({"tileSize": True}, "settings.tileSize"), ({"trainingMode": "slow"}, "settings.trainingMode"),
            ({"device": "gpu"}, "settings.device"), ({"device": "cuda:0"}, "settings.device"),
            ({"cpuFallback": "yes"}, "settings.cpuFallback"), ({"augment": {"fliplr": 2}}, "settings.augment.fliplr"),
            ({"augment": {"hsv_v": -0.1}}, "settings.augment.hsv_v"), ({"augment": []}, "settings.augment"),
            ({"watchdogMinutes": 0}, "settings.watchdogMinutes"),
        ]
        for settings, field in cases:
            with self.subTest(settings=settings):
                with self.assertRaises(FieldError) as ctx:
                    validate_settings(settings)
                self.assertEqual(ctx.exception.field, field)
                self.assertTrue(str(ctx.exception).startswith(field + ":"))
        with self.assertRaises(FieldError) as ctx:
            validate_settings([1])
        self.assertEqual(ctx.exception.field, "settings")

    def test_base_model_descriptions(self):
        self.assertEqual(size_of("yolo26n-cls.pt"), "n")
        self.assertEqual(size_of("yolo11s.pt"), "s")
        self.assertEqual(size_of("yolo26m-seg.pt"), "m")
        self.assertTrue(describe("yolo26n.pt").startswith("YOLO26 nano"))
        self.assertTrue(describe("yolo11s-seg.pt").startswith("YOLO11 (older family) small"))
        self.assertIn("medium", describe("yolo26m-cls.pt"))


class RequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = temp_dir()
        cls.weights = cls.tmp / "weights"
        cls.weights.mkdir()
        (cls.weights / "yolo26n-cls.pt").write_bytes(b"stand-in")
        cls.ds = generate_dataset(cls.tmp / "ds", per_class=4, size_range=(30, 50), long_every=0)

    @classmethod
    def tearDownClass(cls):
        remove(cls.tmp)

    def body(self, **over):
        b = {"model": "line3 coating", "task": "classify", "baseModel": "yolo26n-cls.pt",
             "settings": {"epochs": 2}, "dataset": {"path": str(Path(self.ds["path"]).resolve()),
                                                    "sha256": self.ds["sha256"]}, "requestedBy": "admin@PC1"}
        b.update(over)
        return b

    def test_valid(self):
        r = validate_request(self.body(), self.weights)
        self.assertEqual(r["settings"]["epochs"], 2)
        self.assertEqual(r["dataset"]["sha256"], self.ds["sha256"])

    def test_available_flags(self):
        models = base_models(self.weights)
        self.assertEqual(set(models), {"classify", "segment", "detect"})
        self.assertTrue(next(m for m in models["classify"] if m["name"] == "yolo26n-cls.pt")["available"])
        self.assertFalse(next(m for m in models["classify"] if m["name"] == "yolo26s-cls.pt")["available"])
        self.assertEqual(len(models["detect"]), 5)

    def test_each_bad_field(self):
        good_path = str(Path(self.ds["path"]).resolve())
        cases = [
            ({"model": "bad/name"}, "model", "invalid_field"), ({"model": "x" * 65}, "model", "invalid_field"),
            ({"model": ""}, "model", "invalid_field"), ({"task": "pose"}, "task", "invalid_field"),
            ({"baseModel": "yolo26n.pt"}, "baseModel", "invalid_field"),
            ({"baseModel": "yolo26s-cls.pt"}, "baseModel", "weights_missing"),
            ({"settings": {"batch": 0}}, "settings.batch", "invalid_field"),
            ({"dataset": None}, "dataset", "invalid_field"),
            ({"dataset": {"path": "relative/folder", "sha256": self.ds["sha256"]}}, "dataset.path", "invalid_field"),
            ({"dataset": {"path": str(self.tmp), "sha256": self.ds["sha256"]}}, "dataset.path", "dataset_missing"),
            ({"dataset": {"path": good_path, "sha256": "12"}}, "dataset.sha256", "invalid_field"),
            ({"dataset": {"path": good_path, "sha256": "0" * 64}}, "dataset.sha256", "dataset_changed"),
            ({"requestedBy": 5}, "requestedBy", "invalid_field"),
        ]
        for over, field, code in cases:
            with self.subTest(over=over):
                with self.assertRaises(FieldError) as ctx:
                    validate_request(self.body(**over), self.weights)
                self.assertEqual(ctx.exception.field, field)
                self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(FieldError):
            validate_request([], self.weights)


if __name__ == "__main__":
    unittest.main()
