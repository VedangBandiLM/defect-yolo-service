"""The Python mirror of the inference engine: decoders on hand-made outputs, and a tiny ONNX model end to end."""
import math
import unittest

import numpy as np

from dys_trainer.engine import (F32, Result, aggregate, decide_regions, decode_classification, decode_detection,
                                decode_segmentation, from_raw, nms_indices, tile_probabilities)
from dys_trainer.preprocess import Tile, TilePlan, spec_for

from .helpers import remove, temp_dir

DECISION = {"minConfidence": 0.5, "minMargin": 0.1, "segScoreThreshold": 0.25, "segNmsIou": 0.7,
            "segMaskThreshold": 0.5}


def manifest(task, names, **model):
    m = {"file": "model.onnx", "outputs": [{"name": "output0"}, {"name": "output1"}], "outputIsProbability": True,
         "segFormat": "raw", "detFormat": "raw", "maskChannels": 0}
    m.update(model)
    spec = spec_for(160)
    return {"task": task, "classNames": names, "model": m, "preprocess": spec, "decision": dict(DECISION)}


def plan(w, h, tiles, size=160, scaled=None):
    sw, sh = scaled or (w, h)
    p = TilePlan(w, h, sw, sh, size, 0, "tile")
    p.tiles = [Tile(i, x, y, size) for i, (x, y) in enumerate(tiles)]
    return p


def raw_output(tiles, classes, anchors, boxes, nm=0):
    """boxes: (tile, anchor, cx, cy, w, h, class, score[, coefs])."""
    det = np.zeros((tiles, 4 + classes + nm, anchors), np.float32)
    for b in boxes:
        t, a, cx, cy, w, h, c, s = b[:8]
        det[t, 0:4, a] = (cx, cy, w, h)
        det[t, 4 + c, a] = s
        if nm:
            det[t, 4 + classes:4 + classes + nm, a] = b[8]
    return det


class ClassificationTests(unittest.TestCase):
    def test_mean_aggregation_and_ties(self):
        probs = tile_probabilities(np.array([[0.6, 0.4], [0.4, 0.6]], np.float32), 2, 2, True)
        agg = aggregate(probs, "mean")
        self.assertAlmostEqual(agg[0], 0.5, places=6)
        r = Result()
        decode_classification(np.array([[0.5, 0.5]], np.float32), manifest("classify", ["A", "B"]),
                              plan(10, 10, [(0, 0)]), r)
        self.assertEqual(r.predicted, "A")  # tie: the lower index
        self.assertEqual(r.status, "uncertain")
        self.assertIn("margin", r.uncertain_reason)

    def test_softmax_when_not_probability(self):
        r = Result()
        m = manifest("classify", ["A", "B", "C"], outputIsProbability=False)
        decode_classification(np.array([[0.0, math.log(3.0), 0.0]], np.float32), m, plan(10, 10, [(0, 0)]), r)
        self.assertEqual(r.predicted, "B")
        self.assertAlmostEqual(r.confidence, 0.6, places=6)
        self.assertEqual(r.status, "ok")

    def test_max_aggregation_renormalises(self):
        agg = aggregate([[0.9, 0.1], [0.2, 0.8]], "max")
        self.assertAlmostEqual(agg[0], 0.9 / 1.7)

    def test_nan_is_refused(self):
        with self.assertRaises(ValueError):
            tile_probabilities(np.array([[np.nan, 1.0]], np.float32), 1, 2, True)


class BoxTests(unittest.TestCase):
    def test_nms_class_aware(self):
        boxes = np.array([[0, 0, 10, 10], [0.5, 0.5, 10.5, 10.5], [0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
        keep = nms_indices(boxes, np.array([0, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.6], np.float32), F32(0.7), 300)
        self.assertEqual(keep, [0, 2, 3])

    def test_score_must_exceed_threshold(self):
        det = raw_output(1, 2, 3, [(0, 0, 50, 50, 10, 10, 0, 0.25), (0, 1, 80, 80, 10, 10, 1, 0.2501)])
        kept = from_raw(det, 0, 2, 0, F32(0.25), F32(0.7))
        self.assertEqual([(c.cls, round(float(c.score), 4)) for c in kept], [(1, 0.2501)])

    def test_detection_merges_one_defect_seen_in_two_tiles(self):
        # image 300 x 100, two tiles at x = 0 and x = 140; one box across their overlap
        p = plan(300, 100, [(0, -30), (140, -30)])
        det = raw_output(2, 2, 4, [(0, 0, 150, 80, 20, 20, 1, 0.8), (1, 0, 0, 80, 20, 20, 1, 0.9),
                                   (1, 1, 100, 60, 10, 10, 0, 0.6)])
        r = Result()
        decode_detection({"output0": det}, manifest("detect", ["Dot", "Line"]), p, r)
        self.assertEqual(len(r.regions), 2)
        top = r.regions[0]
        self.assertEqual((top.name, round(top.score, 3)), ("Line", 0.9))
        self.assertEqual((top.x0, top.y0, top.x1, top.y1), (130, 40, 160, 60))
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.scores(["Dot", "Line"])[0], r.regions[1].score)

    def test_box_in_padding_is_cut_to_the_image(self):
        p = plan(50, 40, [(-55, -60)])
        det = raw_output(1, 1, 1, [(0, 0, 50, 60, 20, 20, 0, 0.7)])  # x -15..5 and y -10..10 in the image
        r = Result()
        decode_detection({"output0": det}, manifest("detect", ["Dot"]), p, r)
        self.assertEqual([(g.x0, g.y0, g.x1, g.y1) for g in r.regions], [(0, 0, 5, 10)])

    def test_downscaled_box_maps_back(self):
        p = plan(400, 100, [(0, -30)], scaled=(200, 50))
        det = raw_output(1, 1, 1, [(0, 0, 100, 55, 20, 10, 0, 0.7)])  # 90..110, 20..30 at half scale
        r = Result()
        decode_detection({"output0": det}, manifest("detect", ["Dot"]), p, r)
        self.assertEqual([(g.x0, g.y0, g.x1, g.y1) for g in r.regions], [(180, 40, 220, 60)])

    def test_nothing_found(self):
        r = Result()
        decode_detection({"output0": np.zeros((1, 5, 4), np.float32)}, manifest("detect", ["Dot"]),
                         plan(20, 20, [(0, 0)]), r)
        self.assertEqual((r.status, r.predicted, r.regions), ("nothing_found", None, []))

    def test_uncertain_region(self):
        from dys_trainer.engine import Region

        r = Result(regions=[Region(0, "Dot", 0.4, 0, 0, 2, 2, 4)])
        decide_regions(r, manifest("detect", ["Dot"]))
        self.assertEqual((r.status, r.predicted), ("uncertain", "Dot"))


class SegmentationTests(unittest.TestCase):
    def test_mask_from_prototypes_inside_the_box(self):
        p = plan(160, 160, [(0, 0)])
        nm, mh = 1, 40
        proto = np.ones((1, nm, mh, mh), np.float32)
        det = raw_output(1, 1, 2, [(0, 0, 80, 80, 40, 40, 0, 0.9, [5.0])], nm=nm)
        r = Result()
        decode_segmentation({"output0": det, "output1": proto}, manifest("segment", ["Dot"], maskChannels=1), p, r)
        self.assertEqual(len(r.regions), 1)
        g = r.regions[0]
        self.assertEqual((g.x0, g.y0, g.x1, g.y1), (60, 60, 100, 100))
        self.assertEqual(g.area, 40 * 40)

    def test_negative_coefficients_give_no_mask(self):
        p = plan(160, 160, [(0, 0)])
        proto = np.ones((1, 1, 40, 40), np.float32)
        det = raw_output(1, 1, 1, [(0, 0, 80, 80, 40, 40, 0, 0.9, [-5.0])], nm=1)
        r = Result()
        decode_segmentation({"output0": det, "output1": proto}, manifest("segment", ["Dot"], maskChannels=1), p, r)
        self.assertEqual(r.status, "nothing_found")

    def test_same_instance_in_two_tiles_merges(self):
        p = plan(300, 160, [(0, 0), (140, 0)])
        proto = np.ones((2, 1, 40, 40), np.float32)
        det = raw_output(2, 1, 1, [(0, 0, 150, 80, 20, 20, 0, 0.8, [5.0]), (1, 0, 10, 80, 20, 20, 0, 0.7, [5.0])],
                         nm=1)
        r = Result()
        decode_segmentation({"output0": det, "output1": proto}, manifest("segment", ["Dot"], maskChannels=1), p, r)
        self.assertEqual(len(r.regions), 1)
        self.assertEqual(round(r.regions[0].score, 3), 0.8)


class TinyOnnxTests(unittest.TestCase):
    """A two-class 'classifier' built with onnx.helper: mean grey above 0.5 means class B."""

    @classmethod
    def setUpClass(cls):
        import onnx
        from onnx import TensorProto, helper

        cls.tmp = temp_dir()
        x = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 160, 160])
        y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch", 2])
        w = helper.make_tensor("w", TensorProto.FLOAT, [3, 2], [-10.0, 10.0] * 3)
        b = helper.make_tensor("b", TensorProto.FLOAT, [2], [15.0, -15.0])
        nodes = [helper.make_node("ReduceMean", ["images"], ["m"], axes=[2, 3], keepdims=0),
                 helper.make_node("Gemm", ["m", "w", "b"], ["logits"]),
                 helper.make_node("Softmax", ["logits"], ["output0"], axis=1)]
        graph = helper.make_graph(nodes, "tiny", [x], [y], [w, b])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        cls.path = cls.tmp / "model.onnx"
        onnx.save(model, str(cls.path))

    @classmethod
    def tearDownClass(cls):
        remove(cls.tmp)

    def test_engine_runs_all_tiles(self):
        from dys_trainer.engine import Engine
        from dys_trainer.export import describe_model

        info = describe_model(self.path, "classify", ["A", "B"], 160)
        self.assertTrue(info["outputIsProbability"])
        self.assertEqual(info["inputs"][0]["shape"], [-1, 3, 160, 160])
        m = manifest("classify", ["A", "B"], **info)
        engine = Engine(self.path, m)
        dark = np.full((100, 500), 20, np.uint8)
        r = engine.infer(dark)
        self.assertEqual((r.predicted, r.status, r.tiles), ("A", "ok", 4))
        bright = np.full((50, 50), 240, np.uint8)
        self.assertEqual(engine.infer(bright).predicted, "B")
        bad = engine.infer(np.zeros((3, 3, 3), np.uint8))
        self.assertEqual((bad.status, bad.predicted), ("error", None))
        self.assertIn("preprocessing failed", bad.error)


if __name__ == "__main__":
    unittest.main()
