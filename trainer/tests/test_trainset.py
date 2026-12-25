"""Building the Ultralytics folders: mask components, polygons, boxes, tiles, and test items never trained on."""
import unittest
from pathlib import Path

import numpy as np

from dys_trainer.dataset import load_dataset
from dys_trainer.preprocess import plan_for, spec_for
from dys_trainer.imageio import read_grey
from dys_trainer.samples import generate_dataset
from dys_trainer.trainset import (box_lines, build, class_folder, components, cut_tile, downscale_ids,
                                  mask_to_polygons, polygon_lines, truth_boxes)

from .helpers import remove, temp_dir


class MaskConversionTests(unittest.TestCase):
    def test_components_per_class_8_connected_ignoring_255(self):
        m = np.zeros((10, 10), np.uint8)
        m[1:3, 1:3] = 1          # one Dot blob
        m[3, 3] = 1              # touches diagonally: same component
        m[7:9, 7:9] = 1          # a second Dot blob
        m[1:3, 6:8] = 2          # one Line blob
        m[5, 0:3] = 255          # ignore
        ids, classes = components(m, {1: 0, 2: 1})
        self.assertEqual(sorted(classes.values()), [0, 0, 1])
        self.assertEqual(ids[1, 1], ids[3, 3])
        self.assertNotEqual(ids[1, 1], ids[7, 7])
        self.assertEqual(int(ids[5, 1]), 0)
        self.assertEqual(classes[int(ids[1, 6])], 1)

    def test_truth_boxes(self):
        m = np.zeros((20, 30), np.uint8)
        m[2:5, 3:9] = 1
        m[10:12, 20:21] = 2
        self.assertEqual(truth_boxes(m, {1: 0, 2: 1}), [(0, 3, 2, 9, 5), (1, 20, 10, 21, 12)])

    def test_box_lines_normalised_to_tile(self):
        ids = np.zeros((160, 160), np.int32)
        ids[10:30, 40:80] = 1
        self.assertEqual(box_lines(ids, {1: 3}, 160), ["3 0.375 0.125 0.25 0.125"])

    def test_box_cut_by_tile(self):
        class P:
            scaled_width, scaled_height = 300, 100

        class T:
            x, y, size = 140, -30, 160

        ids = np.zeros((100, 300), np.int32)
        ids[40:60, 100:200] = 7  # crosses the tile's left edge at x = 140
        cut = cut_tile(ids, P, T)
        ys, xs = np.nonzero(cut == 7)
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (0, 59, 70, 89))
        line = box_lines(cut, {7: 0}, 160)[0].split()
        self.assertAlmostEqual(float(line[1]), 30 / 160)
        self.assertAlmostEqual(float(line[3]), 60 / 160)

    def test_polygons(self):
        mask = np.zeros((20, 20), bool)
        mask[5:10, 4:12] = True
        polys = mask_to_polygons(mask)
        self.assertEqual(len(polys), 1)
        self.assertEqual(sorted(map(tuple, polys[0].astype(int).tolist())), [(4, 5), (4, 9), (11, 5), (11, 9)])
        single = np.zeros((5, 5), bool)
        single[2, 3] = True
        self.assertEqual(mask_to_polygons(single)[0].tolist(), [[3, 2], [4, 2], [4, 3], [3, 3]])

    def test_polygon_lines_one_per_piece(self):
        ids = np.zeros((32, 32), np.int32)
        ids[2:6, 2:6] = 1
        ids[20:25, 20:30] = 1  # the same instance in two pieces (cut by a tile border elsewhere)
        lines = polygon_lines(ids, {1: 0}, 32)
        self.assertEqual(len(lines), 2)
        for ln in lines:
            values = [float(v) for v in ln.split()[1:]]
            self.assertTrue(all(0 <= v <= 1 for v in values))

    def test_downscale_ids_nearest(self):
        class P:
            downscaled, scaled_width, scaled_height = True, 2, 2

        ids = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]], np.int32)
        self.assertEqual(downscale_ids(ids, P).tolist(), [[1, 2], [3, 4]])

    def test_class_folders_sort_in_index_order(self):
        names = [class_folder(k, n) for k, n in enumerate(["zeta", "Alpha", "b c", "Ä"])]
        self.assertEqual(sorted(names), names)
        self.assertEqual(names[2], "002_b_c")


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = temp_dir()
        cls.info = generate_dataset(cls.tmp / "ds", per_class=8, seed=4, size_range=(60, 200), long_every=5)

    @classmethod
    def tearDownClass(cls):
        remove(cls.tmp)

    def _tiles_expected(self, ds, task, spec):
        total = {"train": 0, "val": 0}
        for it in ds.job_items(task):
            if it.split in total:
                total[it.split] += len(plan_for(read_grey(it.path), spec).tiles)
        return total

    def test_classify_folders(self):
        ds = load_dataset(self.tmp / "ds", task="classify")
        spec = spec_for(160)
        out = self.tmp / "cls-out"
        summary = build(ds, "classify", spec, out, log=lambda m: None)
        self.assertEqual(summary["classFolders"], ["000_Dot", "001_Line"])
        expected = self._tiles_expected(ds, "classify", spec)
        self.assertEqual(summary["tiles"]["train"], expected["train"])
        files = list((out / "cls").rglob("*.png"))
        test_positions = {f"{i.position:05d}" for i in ds.items if i.split == "test"}
        self.assertTrue(test_positions)
        self.assertFalse(any(f.name.split("_t")[0] in test_positions for f in files))
        for f in (out / "cls" / "train" / "000_Dot").iterdir():
            pos = int(f.name.split("_t")[0])
            self.assertEqual(ds.items[pos].cls, "Dot")

    def test_detect_and_segment_labels(self):
        ds = load_dataset(self.tmp / "ds", task="detect")
        spec = spec_for(160)
        for task, sub in (("detect", "det"), ("segment", "seg")):
            out = self.tmp / f"{sub}-out"
            summary = build(ds, task, spec, out, log=lambda m: None)
            images = sorted((out / sub / "images" / "train").glob("*.png"))
            labels = sorted((out / sub / "labels" / "train").glob("*.txt"))
            self.assertEqual([p.stem for p in images], [p.stem for p in labels])
            self.assertGreater(summary["labels"]["train"], 0)
            yaml = (out / sub / "data.yaml").read_text(encoding="utf-8")
            self.assertIn('0: "000_Dot"', yaml)
            for lab in labels:
                for ln in lab.read_text(encoding="utf-8").splitlines():
                    parts = ln.split()
                    self.assertIn(parts[0], ("0", "1"))
                    if task == "detect":
                        self.assertEqual(len(parts), 5)
                    else:
                        self.assertGreaterEqual(len(parts), 7)
                    self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in parts[1:]))


if __name__ == "__main__":
    unittest.main()
