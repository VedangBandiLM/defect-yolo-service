using DefectYolo.Engine;

namespace DefectYolo.Tests
{
    /// <summary>Object detection: the decoder (NMS, tiles, mapping to the crop), ported from the proof of concept, and the synthetic model end to end.</summary>
    public class DetectionTests : IDisposable
    {
        private readonly TempDir _temp = new();

        public void Dispose() => _temp.Dispose();

        private static ModelManifest Manifest(params string[] classes) => new ModelManifest
        {
            Task = ModelManifest.TaskDetect,
            Purpose = ModelManifest.PurposeTrained,
            ClassNames = classes.ToList(),
            Model = new ModelFileInfo
            {
                Sha256 = "x", DetFormat = "raw",
                Inputs = { new TensorInfo { Name = "images", Shape = { -1, 3, -1, -1 } } },
                Outputs = { new TensorInfo { Name = "output0", Shape = { -1, -1, -1 } } },
            },
            Preprocess = new PreprocessSpec { TileSize = 224, Overlap = 32 },
        };

        /// <summary>A raw detection output [tiles, 4 + classes, anchors], all zero.</summary>
        private static OnnxModel.RunOutput Raw(int tiles, int classes, int anchors, out float[] data)
        {
            data = new float[tiles * (4 + classes) * anchors];
            var o = new OnnxModel.RunOutput();
            o.Data["output0"] = data;
            o.Shapes["output0"] = new long[] { tiles, 4 + classes, anchors };
            return o;
        }

        /// <summary>One anchor: a box (x0, y0)-(x1, y1) in tile pixels with one class score.</summary>
        private static void Box(float[] d, int classes, int anchors, int tile, int a, float x0, float y0, float x1, float y1, int cls, float score)
        {
            int rows = 4 + classes, b = tile * rows * anchors;
            d[b + a] = (x0 + x1) / 2; d[b + anchors + a] = (y0 + y1) / 2;
            d[b + 2 * anchors + a] = x1 - x0; d[b + 3 * anchors + a] = y1 - y0;
            d[b + (4 + cls) * anchors + a] = score;
        }

        [Fact]
        public void Decoder_keeps_the_best_of_overlapping_boxes_and_drops_low_scores()
        {
            var m = Manifest("Hole", "Knot");
            var plan = TilePlanner.Plan(200, 150, m.Preprocess, 128);
            Assert.Single(plan.Tiles);
            var t = plan.Tiles[0];
            var output = Raw(1, 2, 8, out var d);
            // crop pixels -> tile pixels
            float U(int x) => x - t.X;
            float V(int y) => y - t.Y;
            Box(d, 2, 8, 0, 0, U(40), V(30), U(80), V(50), 0, 0.9f);  // Hole
            Box(d, 2, 8, 0, 1, U(41), V(30), U(81), V(51), 0, 0.8f);  // the same Hole, a little shifted: NMS removes it
            Box(d, 2, 8, 0, 2, U(120), V(90), U(150), V(140), 1, 0.6f); // Knot
            Box(d, 2, 8, 0, 3, U(10), V(10), U(20), V(20), 1, 0.2f);  // below the 0.25 score limit
            var r = new InferenceResult { Task = m.Task };

            DetectionDecoder.Decode(output, m, plan, r);

            Assert.Equal(2, r.Instances.Count);
            var hole = r.Instances[0];
            Assert.Equal(("Hole", 40, 30, 80, 50), (hole.ClassName, hole.X0, hole.Y0, hole.X1, hole.Y1));
            Assert.Null(hole.Mask);
            Assert.Equal(40 * 20, hole.AreaPixels);
            Assert.Equal(("Knot", 120, 90, 150, 140), (r.Instances[1].ClassName, r.Instances[1].X0, r.Instances[1].Y0, r.Instances[1].X1, r.Instances[1].Y1));
            Assert.Equal("Hole", r.PredictedClass);
            Assert.Equal(InferenceStatus.Ok, r.Status);
            Assert.Equal(0.9 - 0.6, r.Margin, 5);
            Assert.Equal(2, r.Tiles[0].Detections);
            Assert.Equal(2, r.Tiles[0].Boxes.Count);
        }

        [Fact]
        public void Decoder_unites_one_defect_seen_by_two_tiles_and_finds_nothing_in_empty_output()
        {
            var m = Manifest("Hole", "Knot");
            var plan = TilePlanner.Plan(100, 400, m.Preprocess, 128);
            Assert.Equal(2, plan.Tiles.Count);
            var (t0, t1) = (plan.Tiles[0], plan.Tiles[1]);
            Assert.True(t1.Y < t0.Y + 224, "the tiles overlap");
            var output = Raw(2, 2, 4, out var d);
            int seam = t0.Y + 224; // the defect runs across the end of tile 0
            int y0 = seam - 40, y1 = t1.Y + 60;
            Box(d, 2, 4, 0, 0, 20 - t0.X, y0 - t0.Y, 60 - t0.X, 224, 0, 0.7f);       // its upper part in tile 0
            Box(d, 2, 4, 1, 0, 22 - t1.X, 0, 58 - t1.X, y1 - t1.Y, 0, 0.8f);         // its lower part in tile 1
            Box(d, 2, 4, 1, 1, 10 - t1.X, 300 - t1.Y, 30 - t1.X, 320 - t1.Y, 1, 0.4f); // a Knot elsewhere
            var r = new InferenceResult { Task = m.Task };

            DetectionDecoder.Decode(output, m, plan, r);

            Assert.Equal(2, r.Instances.Count);
            var hole = r.Instances.Single(i => i.ClassName == "Hole");
            Assert.Equal((20, Math.Min(y0, t1.Y), 60, y1), (hole.X0, hole.Y0, hole.X1, hole.Y1));
            Assert.Equal(0.8, hole.Score, 5);
            Assert.Equal("Hole", r.PredictedClass);

            var empty = Raw(2, 2, 4, out _);
            var none = new InferenceResult { Task = m.Task };
            DetectionDecoder.Decode(empty, m, plan, none);
            Assert.Empty(none.Instances);
            Assert.True(none.NoInstanceFound);
            Assert.Null(none.PredictedClass);
            Assert.Equal(InferenceStatus.Uncertain, none.Status);
        }

        [Fact]
        public void Decoder_maps_a_shrunk_crop_back_to_its_own_pixels()
        {
            var m = Manifest("Hole");
            m.Preprocess.MaxTiles = 1;
            var plan = TilePlanner.Plan(600, 300, m.Preprocess, 128);
            Assert.True(plan.Downscaled);
            var t = plan.Tiles[0];
            double f = 600.0 / plan.ScaledWidth;
            var output = Raw(1, 1, 2, out var d);
            Box(d, 1, 2, 0, 0, 50 - t.X, 20 - t.Y, 70 - t.X, 40 - t.Y, 0, 0.95f); // in scaled pixels
            var r = new InferenceResult { Task = m.Task };

            DetectionDecoder.Decode(output, m, plan, r);

            var b = Assert.Single(r.Instances);
            Assert.Equal((int)Math.Floor(50 * f), b.X0);
            Assert.Equal((int)Math.Ceiling(70 * f), b.X1);
            Assert.Equal((int)Math.Floor(20 * 300.0 / plan.ScaledHeight), b.Y0);
            Assert.True(b.X1 <= 600 && b.Y1 <= 300);
        }

        [Fact]
        public void End_to_end_layout_is_read_as_boxes_with_score_and_class()
        {
            var m = Manifest("Hole", "Knot");
            m.Model.DetFormat = "end2end";
            var plan = TilePlanner.Plan(224, 224, m.Preprocess, 128);
            var o = new OnnxModel.RunOutput();
            o.Data["output0"] = new float[] { 10, 20, 50, 60, 0.9f, 1, 0, 0, 5, 5, 0.1f, 0 };
            o.Shapes["output0"] = new long[] { 1, 2, 6 };
            var r = new InferenceResult { Task = m.Task };
            DetectionDecoder.Decode(o, m, plan, r);
            var b = Assert.Single(r.Instances);
            Assert.Equal(("Knot", 10, 20, 50, 60), (b.ClassName, b.X0, b.Y0, b.X1, b.Y1));
        }

        [Fact]
        public void Synthetic_detector_finds_a_dark_spot_in_its_cell()
        {
            string pkg = Assets.PackageFolder(_temp.Sub("detect"), Assets.DetectManifest(), Assets.DetectOnnx);
            using var engine = DefectInferenceEngine.Load(pkg);
            // 64 x 64 is exactly one tile at (0, 0); the spot lies in cell row 2, column 1.
            var r = engine.Infer(Images.Spot(64, 64, 128, 20, 36, 26, 42, 0));
            Assert.Equal(InferenceStatus.Ok, r.Status);
            var b = Assert.Single(r.Instances);
            Assert.Equal(("Dark", 16, 32, 32, 48), (b.ClassName, b.X0, b.Y0, b.X1, b.Y1));
            Assert.Equal(1 / (1 + Math.Exp(-8)), b.Score, 5);

            // A smaller crop is centred in the tile: the cell box moves with it and is cut to the crop.
            var small = engine.Infer(Images.Spot(50, 50, 128, 2, 2, 5, 5, 0));
            var sb = Assert.Single(small.Instances);
            Assert.Equal((0, 0, 9, 9), (sb.X0, sb.Y0, sb.X1, sb.Y1)); // cell (0..16) - 7, cut at 0

            var none = engine.Infer(Images.Uniform(64, 64, 128));
            Assert.Empty(none.Instances);
            Assert.True(none.NoInstanceFound);
        }

        [Fact]
        public void Synthetic_detector_merges_one_spot_seen_by_two_tiles()
        {
            string pkg = Assets.PackageFolder(_temp.Sub("detect"), Assets.DetectManifest(), Assets.DetectOnnx);
            using var engine = DefectInferenceEngine.Load(pkg);
            // 100 x 64 at tile 64, overlap 16: tiles at x = 0 and x = 36. The spot at x 40..46 is in both.
            var r = engine.Infer(Images.Spot(100, 64, 128, 40, 10, 46, 16, 0));
            Assert.Equal(2, r.Plan.Tiles.Count);
            Assert.Equal(36, r.Plan.Tiles[1].X);
            Assert.Equal(1, r.Tiles[0].Detections);
            Assert.Equal(1, r.Tiles[1].Detections);
            var b = Assert.Single(r.Instances);
            // tile 0 sees cell 32..48, tile 1 sees cell 0..16 = 36..52 in the crop; the union is 32..52
            Assert.Equal(("Dark", 32, 0, 52, 16), (b.ClassName, b.X0, b.Y0, b.X1, b.Y1));
        }

        [Fact]
        public void Segmentation_decoder_turns_coefficients_and_prototypes_into_a_mask()
        {
            var m = new ModelManifest
            {
                Task = ModelManifest.TaskSegment, Purpose = ModelManifest.PurposeTrained, ClassNames = { "Hole" },
                Model = new ModelFileInfo { SegFormat = "raw", MaskChannels = 1, Outputs = { new TensorInfo { Name = "output0" }, new TensorInfo { Name = "output1" } } },
                Preprocess = new PreprocessSpec { TileSize = 32, Overlap = 0 },
            };
            var plan = TilePlanner.Plan(32, 32, m.Preprocess, 0);
            // one anchor: box 8..24 x 4..12, score 0.9, coefficient 5; prototypes all 1 -> logit 5 inside the box
            var det = new float[] { 16, 8, 16, 8, 0.9f, 5f };
            var proto = Enumerable.Repeat(1f, 8 * 8).ToArray();
            var o = new OnnxModel.RunOutput();
            o.Data["output0"] = det; o.Shapes["output0"] = new long[] { 1, 6, 1 };
            o.Data["output1"] = proto; o.Shapes["output1"] = new long[] { 1, 1, 8, 8 };
            var r = new InferenceResult { Task = m.Task };
            SegmentationDecoder.Decode(o, m, plan, r);
            var inst = Assert.Single(r.Instances);
            Assert.Equal((8, 4, 24, 12), (inst.X0, inst.Y0, inst.X1, inst.Y1));
            Assert.Equal(16 * 8, inst.AreaPixels);
            Assert.Equal("Hole", r.PredictedClass);
        }
    }
}
