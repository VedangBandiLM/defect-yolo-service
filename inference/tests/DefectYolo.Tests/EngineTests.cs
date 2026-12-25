using DefectYolo.Engine;

namespace DefectYolo.Tests
{
    /// <summary>Tile plan, shrinking, area resize and tensor values (ported from the proof of concept unchanged).</summary>
    public class TilingTests
    {
        private static PreprocessSpec Spec(int size = 224, int overlap = 32, int max = 16, string mode = "tile") =>
            new PreprocessSpec { TileSize = size, Overlap = overlap, MaxTiles = max, Mode = mode };

        [Theory]
        [InlineData(100, 224, 32, 1)]
        [InlineData(224, 224, 32, 1)]
        [InlineData(225, 224, 32, 2)]
        [InlineData(416, 224, 32, 2)]
        [InlineData(417, 224, 32, 3)]
        [InlineData(1200, 224, 32, 7)]
        public void CountAlong_covers_length_with_minimum_overlap(int length, int size, int overlap, int expected)
        {
            Assert.Equal(expected, TilePlanner.CountAlong(length, size, overlap));
            var p = TilePlanner.Positions(length, size, expected);
            if (length > size)
            {
                Assert.Equal(0, p[0]);
                Assert.Equal(length - size, p[^1]);
                for (int i = 1; i < p.Length; i++) Assert.True(p[i - 1] + size - p[i] >= overlap, "overlap below minimum");
            }
        }

        [Fact]
        public void Small_crop_is_centred_and_padded_at_native_scale()
        {
            var plan = TilePlanner.Plan(180, 180, Spec(), 99);
            Assert.False(plan.Downscaled);
            Assert.Single(plan.Tiles);
            Assert.Equal(-22, plan.Tiles[0].X);
            Assert.Equal(-22, plan.Tiles[0].Y);
            Assert.Null(plan.Warning);
        }

        [Fact]
        public void Long_streak_is_tiled_not_squeezed()
        {
            var plan = TilePlanner.Plan(180, 1200, Spec(), 0);
            Assert.False(plan.Downscaled);
            Assert.Equal(7, plan.Tiles.Count);
        }

        [Fact]
        public void Very_long_crop_is_shrunk_with_a_warning()
        {
            var plan = TilePlanner.Plan(200, 6000, Spec(), 0);
            Assert.True(plan.Downscaled);
            Assert.True(plan.Tiles.Count <= 16);
            Assert.NotNull(plan.Warning);
            Assert.Contains("shrunk", plan.Warning);
        }

        [Fact]
        public void Shrink_search_takes_the_first_step_that_fits()
        {
            // 212 x 3840 at tile 224, overlap 32, 16 tiles: 1 x 20 tiles at native scale, so the crop must shrink.
            var plan = TilePlanner.Plan(212, 3840, Spec(), 0);
            Assert.True(plan.Downscaled);
            int k = 0;
            while (TilePlanner.CountAlong(TilePlanner.ScaledLength(212, k), 224, 32) * TilePlanner.CountAlong(TilePlanner.ScaledLength(3840, k), 224, 32) > 16) k++;
            Assert.Equal(TilePlanner.ScaledLength(3840, k), plan.ScaledHeight);
            Assert.Equal(TilePlanner.ScaledLength(212, k), plan.ScaledWidth);
            Assert.True(plan.Tiles.Count <= 16);
        }

        [Fact]
        public void Letterbox_never_enlarges()
        {
            var small = TilePlanner.Plan(100, 50, Spec(mode: "letterbox"), 0);
            Assert.Equal(100, small.ScaledWidth);
            Assert.Equal(50, small.ScaledHeight);
            var big = TilePlanner.Plan(1000, 200, Spec(mode: "letterbox"), 0);
            Assert.Equal(224, big.ScaledWidth);
            Assert.Equal(45, big.ScaledHeight);
        }

        [Fact]
        public void Lower_median()
        {
            Assert.Equal(2, Preprocessor.LowerMedian(new byte[] { 4, 1, 3, 2 }));
            Assert.Equal(5, Preprocessor.LowerMedian(new byte[] { 5 }));
            Assert.Equal(7, Preprocessor.LowerMedian(new byte[] { 7, 7, 200 }));
        }

        [Fact]
        public void Area_resize_averages_exactly_and_rounds_half_up()
        {
            var src = new byte[] { 0, 1, 10, 20, 2, 3, 30, 40, 100, 100, 0, 0, 100, 101, 0, 0 };
            var dst = Preprocessor.AreaResize(src, 4, 4, 2, 2);
            Assert.Equal(new byte[] { 2, 25, 100, 0 }, dst); // 1.5 -> 2, 25, 100.25 -> 100, 0
            var half = Preprocessor.AreaResize(new byte[] { 0, 1 }, 2, 1, 1, 1);
            Assert.Equal(1, half[0]); // 0.5 rounds up
            var thirds = Preprocessor.AreaResize(new byte[] { 0, 90, 180 }, 3, 1, 2, 1);
            Assert.Equal(new byte[] { 30, 150 }, thirds); // (0 + 0.5*90)/1.5, (0.5*90 + 180)/1.5
        }

        [Fact]
        public void Tensor_is_float32_divided_by_255_with_median_padding()
        {
            var px = new byte[10 * 10];
            for (int i = 0; i < px.Length; i++) px[i] = (byte)(i % 7 * 30);
            var spec = Spec(size: 32, overlap: 0);
            var input = Preprocessor.Prepare(new GrayImage(10, 10, px), spec);
            Assert.Equal(new long[] { 1, 3, 32, 32 }, input.Shape);
            int pad = Preprocessor.LowerMedian(px);
            Assert.Equal((float)pad / 255f, input.Tensor[0]); // corner is padding
            // pixel (0,0) of the crop sits at (11,11) of the tile
            Assert.Equal((float)px[0] / 255f, input.Tensor[11 * 32 + 11]);
            Assert.Equal(input.Tensor[11 * 32 + 12], input.Tensor[1024 + 11 * 32 + 12]); // channels equal
        }

        [Fact]
        public void Constant_padding_and_normalisation_use_the_spec()
        {
            var spec = new PreprocessSpec { TileSize = 32, Overlap = 0, PadMode = "constant", PadValue = 7, Mean = new[] { 0.5, 0.5, 0.5 }, Std = new[] { 0.25, 0.25, 0.25 } };
            var input = Preprocessor.Prepare(Images.Uniform(4, 4, 255), spec);
            Assert.Equal((7.0 / 255.0 - 0.5) / 0.25, input.Tensor[0], 5);
            Assert.Equal(2.0, input.Tensor[14 * 32 + 14], 6);
        }

        [Fact]
        public void Pixel_hash_depends_on_size_and_pixels()
        {
            var a = new GrayImage(2, 3, new byte[6]);
            var b = new GrayImage(3, 2, new byte[6]);
            Assert.NotEqual(a.PixelHash(), b.PixelHash());
            Assert.Equal(a.PixelHash(), new GrayImage(2, 3, new byte[6]).PixelHash());
        }

        [Fact]
        public void Invalid_specs_are_refused()
        {
            Assert.Throws<InvalidOperationException>(() => new PreprocessSpec { TileSize = 100 }.Validate());
            Assert.Throws<InvalidOperationException>(() => new PreprocessSpec { TileSize = 64, Overlap = 32 }.Validate());
            Assert.Throws<InvalidOperationException>(() => new PreprocessSpec { Resize = "bilinear" }.Validate());
            Assert.Throws<InvalidOperationException>(() => new PreprocessSpec { Channels = 3, Mean = new double[] { 0 } }.Validate());
        }
    }

    /// <summary>Classification decoding, NMS and latency statistics (ported from the proof of concept).</summary>
    public class DecoderTests
    {
        private static ModelManifest Manifest(params string[] classes) => new ModelManifest
        {
            Task = "classify", Purpose = "trained", ClassNames = classes.ToList(),
            Model = new ModelFileInfo { OutputIsProbability = true },
        };

        private static TilePlan Plan(int tiles)
        {
            var spec = new PreprocessSpec { TileSize = 32, Overlap = 0, MaxTiles = 16 };
            return TilePlanner.Plan(32 * tiles, 32, spec, 0);
        }

        [Fact]
        public void Mean_aggregation_and_margin()
        {
            var m = Manifest("a", "b", "c");
            var r = new InferenceResult();
            ClassificationDecoder.Decode(new float[] { 0.8f, 0.1f, 0.1f, 0.4f, 0.5f, 0.1f }, m, Plan(2), r);
            Assert.Equal("a", r.PredictedClass);
            Assert.Equal(0.6, r.Confidence, 5);
            Assert.Equal(0.3, r.Margin, 5);
            Assert.Equal(InferenceStatus.Ok, r.Status);
            Assert.Equal(2, r.Tiles.Count);
            Assert.Equal("b", r.Tiles[1].TopClassName);
        }

        [Fact]
        public void Max_aggregation_keeps_a_clear_single_tile()
        {
            var m = Manifest("background-ish", "hole");
            m.Preprocess.TileAggregation = "max";
            var r = new InferenceResult();
            ClassificationDecoder.Decode(new float[] { 0.9f, 0.1f, 0.9f, 0.1f, 0.02f, 0.98f }, m, Plan(3), r);
            Assert.Equal("hole", r.PredictedClass);
        }

        [Fact]
        public void Low_confidence_or_margin_is_uncertain()
        {
            var m = Manifest("a", "b");
            var r = new InferenceResult();
            ClassificationDecoder.Decode(new float[] { 0.52f, 0.48f }, m, Plan(1), r);
            Assert.Equal(InferenceStatus.Uncertain, r.Status);
            Assert.Contains("margin", r.UncertainReason);
            Assert.Equal("a", r.PredictedClass); // the class is still given, flagged
        }

        [Fact]
        public void Logits_are_softmaxed_when_the_graph_has_no_softmax()
        {
            var m = Manifest("a", "b");
            m.Model.OutputIsProbability = false;
            var r = new InferenceResult();
            ClassificationDecoder.Decode(new float[] { 2f, 0f }, m, Plan(1), r);
            Assert.Equal(1 / (1 + Math.Exp(-2)), r.Confidence, 6);
        }

        [Fact]
        public void Nan_output_is_an_error_not_a_prediction()
        {
            Assert.Throws<InvalidOperationException>(() => ClassificationDecoder.TileProbabilities(new[] { float.NaN, 1f }, 1, 2, true));
        }

        [Fact]
        public void Ties_go_to_the_lower_class_index()
        {
            var m = Manifest("a", "b", "c");
            var r = new InferenceResult();
            ClassificationDecoder.Decode(new float[] { 0.2f, 0.4f, 0.4f }, m, Plan(1), r);
            Assert.Equal("b", r.PredictedClass);
            Assert.Equal(0, r.Margin, 9);
        }

        [Fact]
        public void Nms_is_class_aware()
        {
            var boxes = new List<float[]> { new float[] { 0, 0, 10, 10 }, new float[] { 1, 1, 11, 11 }, new float[] { 1, 1, 11, 11 } };
            var keep = SegmentationDecoder.NmsIndices(boxes, new[] { 0, 0, 1 }, new[] { 0.9f, 0.8f, 0.7f }, 0.5f, 300);
            Assert.Equal(new[] { 0, 2 }, keep);
        }

        [Fact]
        public void Nms_keeps_boxes_below_the_iou_limit_and_stops_at_the_maximum()
        {
            var boxes = new List<float[]> { new float[] { 0, 0, 10, 10 }, new float[] { 5, 0, 15, 10 }, new float[] { 30, 30, 40, 40 } };
            // IoU of the first two is 50 / 150 = 0.33
            Assert.Equal(new[] { 0, 1, 2 }, SegmentationDecoder.NmsIndices(boxes, new[] { 0, 0, 0 }, new[] { 0.9f, 0.8f, 0.7f }, 0.5f, 300));
            Assert.Equal(new[] { 0, 2 }, SegmentationDecoder.NmsIndices(boxes, new[] { 0, 0, 0 }, new[] { 0.9f, 0.8f, 0.7f }, 0.3f, 300));
            Assert.Equal(new[] { 0 }, SegmentationDecoder.NmsIndices(boxes, new[] { 0, 0, 0 }, new[] { 0.9f, 0.8f, 0.7f }, 0.5f, 1));
            Assert.Equal(50f / 150f, SegmentationDecoder.Iou(0, 0, 10, 10, 5, 0, 15, 10), 6);
        }

        [Fact]
        public void Percentiles_use_nearest_rank()
        {
            var s = LatencyStats.From(Enumerable.Range(1, 100).Select(i => (double)i));
            Assert.Equal(50, s.Median);
            Assert.Equal(95, s.P95);
            Assert.Equal(99, s.P99);
            Assert.Equal(100, s.Max);
            var few = LatencyStats.From(new double[] { 3, 1, 2 });
            Assert.Equal(2, few.Median);
            Assert.Equal(3, few.P99);
            Assert.NotNull(few.Caveat);
        }
    }

    /// <summary>The manifest: what it needs, and what it tolerates.</summary>
    public class ManifestTests
    {
        [Fact]
        public void A_valid_synthetic_manifest_has_no_problems_and_round_trips()
        {
            var m = Assets.ClassifyManifest();
            Assert.Empty(m.Validate());
            var back = ModelManifest.Parse(m.ToJson());
            Assert.Equal(m.ClassNames, back.ClassNames);
            Assert.Equal(m.Model.Sha256, back.Model.Sha256);
            Assert.Contains("\"schemaVersion\": 1", m.ToJson());
            Assert.Contains("\"outputIsProbability\": true", m.ToJson());
        }

        [Fact]
        public void Unknown_fields_and_the_package_block_are_read()
        {
            var m = Assets.ClassifyManifest();
            string json = m.ToJson().TrimEnd().TrimEnd('}') +
                ",\"sourceWeights\":\"x.pt\",\"package\":{\"format\":\"dys-package-1\",\"jobId\":\"j1\",\"datasetVersion\":8,\"settings\":{\"epochs\":40},\"trainer\":{\"version\":\"1.0.0\"}}}";
            var back = ModelManifest.Parse(json);
            Assert.Equal("dys-package-1", back.Package.Format);
            Assert.Equal(8, back.Package.DatasetVersion);
            Assert.Equal(40, (int)back.Package.Settings["epochs"]);
            Assert.Empty(back.Validate());
        }

        [Fact]
        public void A_value_of_the_wrong_type_in_an_informational_block_is_skipped_but_not_in_the_model_block()
        {
            var m = Assets.ClassifyManifest();
            string json = m.ToJson().TrimEnd().TrimEnd('}') + ",\"training\":{\"epochs\":\"forty\",\"device\":\"cpu\"}}";
            var back = ModelManifest.Parse(json);
            Assert.Equal("cpu", back.Training.Device);
            Assert.Equal(0, back.Training.Epochs);
            string broken = m.ToJson().Replace("\"tileSize\": 32", "\"tileSize\": \"big\"");
            Assert.ThrowsAny<Newtonsoft.Json.JsonException>(() => ModelManifest.Parse(broken));
        }

        [Fact]
        public void Purpose_task_and_formats_are_checked()
        {
            var m = Assets.DetectManifest();
            Assert.Empty(m.Validate());
            m.Model.DetFormat = null;
            Assert.Contains(m.Validate(), p => p.Contains("Unknown detection output format"));
            m = Assets.ClassifyManifest();
            m.Purpose = "integration-test";
            Assert.Contains(m.Validate(), p => p.Contains("Unknown purpose"));
            m = Assets.ClassifyManifest();
            m.Task = "pose";
            Assert.Contains(m.Validate(), p => p.Contains("Unknown task"));
            Assert.True(ModelManifest.FindsRegions(ModelManifest.TaskDetect) && !ModelManifest.FindsRegions(ModelManifest.TaskClassify));
            Assert.Equal("detection", ModelManifest.TaskWord(ModelManifest.TaskDetect));
        }
    }
}
