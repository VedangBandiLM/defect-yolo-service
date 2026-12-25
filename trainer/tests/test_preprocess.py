"""Tiling and tensors (spec version 1): tiles cover the image, nothing is ever cut off, nothing is enlarged."""
import random
import unittest

import numpy as np

from dys_trainer.preprocess import (DEFAULT_SPEC, area_resize, count_along, lower_median, plan_tiles, positions,
                                    prepare, scaled_pixels, spec_for, tile_pixels)


def covered(plan) -> np.ndarray:
    seen = np.zeros((plan.scaled_height, plan.scaled_width), dtype=bool)
    for t in plan.tiles:
        x0, y0 = max(0, t.x), max(0, t.y)
        x1, y1 = min(plan.scaled_width, t.x + t.size), min(plan.scaled_height, t.y + t.size)
        seen[y0:y1, x0:x1] = True
    return seen


class TilingTests(unittest.TestCase):
    def test_counts_and_positions(self):
        self.assertEqual(count_along(320, 320, 32), 1)
        self.assertEqual(count_along(321, 320, 32), 2)
        self.assertEqual(count_along(3840, 320, 32), 14)
        self.assertEqual(positions(500, 224, 3), [0, 138, 276])
        self.assertEqual(positions(100, 224, 1), [-62])

    def test_small_image_is_centred_not_enlarged(self):
        plan = plan_tiles(100, 60, spec_for(320), 0)
        self.assertFalse(plan.downscaled)
        self.assertEqual(len(plan.tiles), 1)
        self.assertEqual((plan.tiles[0].x, plan.tiles[0].y), (-110, -130))

    def test_long_image_native_scale_at_320(self):
        plan = plan_tiles(212, 3840, spec_for(320), 0)
        self.assertFalse(plan.downscaled)
        self.assertEqual(len(plan.tiles), 14)

    def test_long_image_shrinks_to_fit_max_tiles(self):
        spec = spec_for(224)
        plan = plan_tiles(212, 3840, spec, 0)
        self.assertTrue(plan.downscaled)
        self.assertEqual((plan.scaled_width, plan.scaled_height), (170, 3072))  # scale 1 / 1.25
        self.assertEqual(len(plan.tiles), 16)

    def test_tiles_cover_every_pixel_and_stay_within_limits(self):
        rng = random.Random(7)
        for _ in range(300):
            w, h = rng.randint(1, 5000), rng.randint(1, 5000)
            spec = spec_for(rng.choice([160, 224, 256, 320, 416, 512, 640]))
            plan = plan_tiles(w, h, spec, 0)
            self.assertLessEqual(len(plan.tiles), spec["maxTiles"])
            self.assertTrue(covered(plan).all(), f"{w}x{h} tile {spec['tileSize']}")
            self.assertLessEqual(plan.scaled_width, w)
            self.assertLessEqual(plan.scaled_height, h)
            xs = sorted({t.x for t in plan.tiles})
            ys = sorted({t.y for t in plan.tiles})
            if plan.scaled_width > spec["tileSize"]:
                self.assertEqual(xs[0], 0)
                self.assertEqual(xs[-1] + spec["tileSize"], plan.scaled_width)
                self.assertTrue(all(b - a <= spec["tileSize"] - spec["overlap"] for a, b in zip(xs, xs[1:])))
            if plan.scaled_height > spec["tileSize"]:
                self.assertEqual(ys[0], 0)
                self.assertEqual(ys[-1] + spec["tileSize"], plan.scaled_height)

    def test_row_order_indexes(self):
        plan = plan_tiles(700, 700, spec_for(320), 0)
        self.assertEqual([t.index for t in plan.tiles], list(range(9)))
        self.assertEqual([(t.x, t.y) for t in plan.tiles[:3]], [(0, 0), (190, 0), (380, 0)])


class PixelTests(unittest.TestCase):
    def test_lower_median(self):
        self.assertEqual(lower_median(np.array([1, 2, 3, 4], np.uint8)), 2)
        self.assertEqual(lower_median(np.array([9], np.uint8)), 9)

    def test_area_resize(self):
        src = np.array([[0, 10, 20, 30], [40, 50, 60, 70], [80, 90, 100, 110], [120, 130, 140, 150]], np.uint8)
        self.assertEqual(area_resize(src, 2, 2).tolist(), [[25, 45], [105, 125]])
        flat = np.full((7, 13), 77, np.uint8)
        self.assertTrue((area_resize(flat, 5, 3) == 77).all())
        with self.assertRaises(ValueError):
            area_resize(src, 5, 2)

    def test_padding_and_tensor(self):
        img = np.arange(50 * 30, dtype=np.uint32).reshape(30, 50).astype(np.uint8)
        spec = spec_for(160)
        tensor, plan, tiles = prepare(img, spec)
        self.assertEqual(tensor.shape, (1, 3, 160, 160))
        self.assertEqual(tensor.dtype, np.float32)
        t = plan.tiles[0]
        self.assertEqual(int(tiles[0, 0, 0]), plan.pad_value)
        self.assertEqual(tiles[0, -t.y, -t.x], img[0, 0])
        self.assertEqual(tensor[0, 2, -t.y, -t.x], np.float32(img[0, 0]) / np.float32(255.0))
        self.assertTrue(np.array_equal(tensor[0, 0], tensor[0, 1]))

    def test_tile_pixels_match_scaled(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(400, 1300), dtype=np.uint8)
        plan = plan_tiles(1300, 400, dict(DEFAULT_SPEC), 5)
        scaled = scaled_pixels(img, plan)
        for t in plan.tiles:
            px = tile_pixels(scaled, plan, t)
            x0, y0 = max(0, t.x), max(0, t.y)
            x1, y1 = min(plan.scaled_width, t.x + t.size), min(plan.scaled_height, t.y + t.size)
            self.assertTrue(np.array_equal(px[y0 - t.y:y1 - t.y, x0 - t.x:x1 - t.x], scaled[y0:y1, x0:x1]))


if __name__ == "__main__":
    unittest.main()
