"""Dataset reading and validation (docs/CONTRACT.md, section 1): every error names the item or field at fault."""
import json
import unittest
from pathlib import Path

import numpy as np

from dys_trainer.common import ordinal_key, sha256_file
from dys_trainer.dataset import DatasetError, load_dataset
from dys_trainer.imageio import write_png
from dys_trainer.samples import generate_dataset, write_dataset_json
from dys_trainer.split import assign, bucket_from_hex

from .helpers import remove, temp_dir


def small_dataset(root: Path, **kw) -> dict:
    args = dict(per_class=8, size_range=(40, 80), long_every=0, seed=3)
    args.update(kw)
    return generate_dataset(root, **args)


def rewrite(root: Path, change) -> str:
    doc = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    change(doc)
    return write_dataset_json(root, doc)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir()
        self.root = self.tmp / "ds"
        self.info = small_dataset(self.root)

    def tearDown(self):
        remove(self.tmp)

    def assertFails(self, *needles, code=None, task=None, sha=None):
        with self.assertRaises(DatasetError) as ctx:
            load_dataset(self.root, expected_sha256=sha, task=task)
        text = str(ctx.exception)
        for n in needles:
            self.assertIn(n, text)
        if code:
            self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def test_valid_dataset_loads_and_splits(self):
        ds = load_dataset(self.root, expected_sha256=self.info["sha256"], task="classify")
        self.assertEqual(len(ds.items), 16)
        counts = ds.counts(ds.items)
        self.assertEqual(sum(counts.values()), 16)
        self.assertGreater(counts["train"], 0)
        self.assertGreater(counts["test"], 0)
        self.assertEqual([c.name for c in ds.job_classes("classify")], ["Dot", "Line"])

    def test_split_follows_the_rule_per_class_in_name_order(self):
        ds = load_dataset(self.root)
        for cls in ("Dot", "Line"):
            members = sorted([i for i in ds.items if i.cls == cls], key=lambda i: (ordinal_key(i.name), i.id))
            expected = assign([bucket_from_hex(i.sha256) for i in members], 20, 15, 4)
            self.assertEqual([i.split for i in members], expected)

    def test_dataset_sha_mismatch(self):
        self.assertFails("does not match", code="dataset_changed", sha="0" * 64)

    def test_wrong_format(self):
        rewrite(self.root, lambda d: d.update(format="other"))
        self.assertFails("format")

    def test_class_index_gap_and_duplicate_name(self):
        rewrite(self.root, lambda d: d["classes"].__setitem__(1, {"index": 2, "name": "Dot"}))
        e = self.assertFails("no gaps", "used twice")
        self.assertTrue(any("classes" in p for p in e.problems))

    def test_unknown_class_names_the_item(self):
        rewrite(self.root, lambda d: d["items"][3].update({"class": "Nope"}))
        self.assertFails("item 0004", '"Nope"')

    def test_duplicate_id(self):
        rewrite(self.root, lambda d: d["items"][5].update({"id": "0001"}))
        self.assertFails("item 0001", "used twice")

    def test_paths_must_stay_inside(self):
        rewrite(self.root, lambda d: (d["items"][0].update({"file": "../outside.png"}),
                                      d["items"][1].update({"file": "C:/abs.png"}),
                                      d["items"][2].update({"file": "/abs.png"})))
        e = self.assertFails("item 0001", "item 0002", "item 0003", "relative path inside")
        self.assertEqual(len(e.problems), 3)

    def test_missing_file(self):
        (self.root / "images" / "0002.png").unlink()
        self.assertFails("item 0002", "not found", code="dataset_files")

    def test_sha256_mismatch_names_item(self):
        rewrite(self.root, lambda d: d["items"][4].update({"sha256": "a" * 64}))
        self.assertFails("item 0005", "SHA-256", code="dataset_files")

    def test_bad_sha_format(self):
        rewrite(self.root, lambda d: d["items"][4].update({"sha256": "ABC"}))
        self.assertFails("item 0005", "64 lower-case hex")

    def test_given_rule_needs_split(self):
        def change(d):
            d["split"] = {"rule": "given"}
            for it in d["items"]:
                it["split"] = "train"
            del d["items"][6]["split"]
        rewrite(self.root, change)
        self.assertFails("item 0007", "split is needed")

    def test_given_rule_uses_the_given_splits(self):
        def change(d):
            d["split"] = {"rule": "given"}
            for k, it in enumerate(d["items"]):
                it["split"] = ["train", "train", "val", "test"][k % 4]
        rewrite(self.root, change)
        ds = load_dataset(self.root)
        self.assertEqual([i.split for i in ds.items][:4], ["train", "train", "val", "test"])

    def test_file_hash_disagreement_lists_items(self):
        ds = load_dataset(self.root)
        wrong = next(i for i in ds.items if i.split == "train")
        rewrite(self.root, lambda d: next(it for it in d["items"] if it["id"] == wrong.id).update({"split": "test"}))
        self.assertFails(f"item {wrong.id}", "carries split test", code="split_mismatch")

    def test_split_percent_checks(self):
        rewrite(self.root, lambda d: d["split"].update({"testPercent": 60, "valPercent": 50}))
        self.assertFails("below 100")
        rewrite(self.root, lambda d: d["split"].update({"testPercent": "x"}))
        self.assertFails("split.testPercent")

    def test_class_without_train_item(self):
        def change(d):
            d["classes"].append({"index": 2, "name": "Empty"})
            d["split"] = {"rule": "given"}
            for it in d["items"]:
                it["split"] = "train"
            d["items"][0].update({"class": "Empty", "split": "test"})
        rewrite(self.root, change)
        self.assertFails("no train item", "Empty", code="dataset_classes")

    def test_duplicate_bytes_in_two_classes_warn(self):
        def change(d):
            line = next(it for it in d["items"] if it["class"] == "Line")
            dot = d["items"][0]
            line["file"], line["sha256"] = dot["file"], dot["sha256"]
        rewrite(self.root, change)
        ds = load_dataset(self.root)
        self.assertTrue(any("same bytes" in w for w in ds.warnings))


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir()
        self.root = self.tmp / "ds"
        small_dataset(self.root, classes=("Dot", "Line", "Blot"), classification_only=("Blot",))

    def tearDown(self):
        remove(self.tmp)

    def test_segment_skips_classification_only(self):
        ds = load_dataset(self.root, task="segment")
        self.assertEqual([c.name for c in ds.job_classes("segment")], ["Dot", "Line"])
        self.assertTrue(all(i.cls != "Blot" for i in ds.job_items("segment")))
        self.assertTrue(any("classificationOnly" in w for w in ds.warnings))
        blots = sum(1 for i in ds.items if i.cls == "Blot")
        self.assertGreater(blots, 0)
        self.assertEqual(ds.skipped, {"noMask": 0, "classificationOnly": blots})
        self.assertEqual(load_dataset(self.root, task="classify").skipped, {"noMask": 0, "classificationOnly": 0})

    def test_mask_size_must_match(self):
        write_png(self.root / "masks" / "0001.png", np.zeros((5, 5), np.uint8))
        with self.assertRaises(DatasetError) as ctx:
            load_dataset(self.root, task="detect")
        self.assertIn("item 0001", str(ctx.exception))
        self.assertIn("5x5", str(ctx.exception))

    def test_mask_values_checked(self):
        path = self.root / "masks" / "0002.png"
        from dys_trainer.imageio import read_mask

        m = read_mask(path)
        m[0, 0] = 9
        m[0, 1] = 3  # Blot is classificationOnly
        write_png(path, m)
        with self.assertRaises(DatasetError) as ctx:
            load_dataset(self.root, task="segment")
        text = str(ctx.exception)
        self.assertIn("item 0002", text)
        self.assertIn("9 (no class has index 8)", text)
        self.assertIn("3 (Blot is classificationOnly)", text)
        load_dataset(self.root, task="classify")  # classification does not read masks

    def test_colour_mask_refused(self):
        import cv2

        path = self.root / "masks" / "0003.png"
        cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tofile(str(path))
        with self.assertRaises(DatasetError) as ctx:
            load_dataset(self.root, task="segment")
        self.assertIn("item 0003", str(ctx.exception))

    def test_segment_needs_masks(self):
        rewrite(self.root, lambda d: [it.pop("mask", None) for it in d["items"]])
        with self.assertRaises(DatasetError) as ctx:
            load_dataset(self.root, task="segment")
        self.assertIn("no item has a mask", str(ctx.exception))


class ImageReadingTests(unittest.TestCase):
    def test_colour_converts_with_bt601_fixed_point(self):
        from dys_trainer.imageio import to_grey

        bgr = np.array([[[10, 200, 30], [7, 7, 7]]], dtype=np.uint8)
        g = to_grey(bgr)
        self.assertEqual(int(g[0, 0]), (30 * 4899 + 200 * 9617 + 10 * 1868 + 8192) >> 14)
        self.assertEqual(int(g[0, 1]), 7)

    def test_sixteen_bit_keeps_high_byte(self):
        from dys_trainer.imageio import to_grey

        g = to_grey(np.array([[0x1234, 0xFF00]], dtype=np.uint16))
        self.assertEqual(g.tolist(), [[0x12, 0xFF]])


if __name__ == "__main__":
    unittest.main()
