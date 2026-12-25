using DefectYolo.Engine;

namespace DefectYolo.Tests
{
    /// <summary>
    /// Tests that need a real ONNX session, on the synthetic classifier (tests/assets/classify.onnx). Ported from the
    /// proof of concept, which ran them on generic pretrained weights.
    /// </summary>
    public class PipelineTests : IDisposable
    {
        private readonly TempDir _temp = new();
        private readonly string _package;

        public PipelineTests()
        {
            _package = Assets.PackageFolder(_temp.Sub("classify"), Assets.ClassifyManifest(), Assets.ClassifyOnnx);
        }

        public void Dispose() => _temp.Dispose();

        [Fact]
        public void Synthetic_classifier_gives_the_expected_probabilities()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            foreach (byte level in new byte[] { 51, 128, 204 })
            {
                // 40 x 40 at tile 32, overlap 8: 2 x 2 tiles, all inside the crop, so every tile's mean is level / 255.
                var r = engine.Infer(Images.Uniform(40, 40, level));
                Assert.Equal(4, r.Plan.Tiles.Count);
                var expected = Assets.ClassifyProbabilities(level / 255f);
                for (int c = 0; c < 3; c++) Assert.Equal(expected[c], r.Probabilities[c], 1e-5);
            }
            Assert.Equal("Dark", engine.Infer(Images.Uniform(20, 20, 30)).PredictedClass);
            Assert.Equal("Mid", engine.Infer(Images.Uniform(20, 20, 128)).PredictedClass);
            Assert.Equal("Bright", engine.Infer(Images.Uniform(20, 20, 220)).PredictedClass);
        }

        [Fact]
        public void Engine_reports_errors_without_a_class_and_never_throws()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            var ok = engine.Infer(Images.Noise(180, 180, 1), "ok");
            Assert.NotEqual(InferenceStatus.Error, ok.Status);
            Assert.NotNull(ok.PredictedClass);
            Assert.True(ok.Timings.ModelRunMs > 0);
            var bad = engine.Infer(null, "bad");
            Assert.Equal(InferenceStatus.Error, bad.Status);
            Assert.Null(bad.PredictedClass);
            Assert.Empty(bad.TopK);
        }

        [Fact]
        public void A_model_failure_after_a_success_gives_an_error_without_the_previous_class()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            var good = engine.Infer(Images.Uniform(30, 30, 200), "good");
            Assert.Equal("Bright", good.PredictedClass);
            // An all-black tile makes the synthetic graph return NaN.
            var black = engine.Infer(Images.Uniform(30, 30, 0), "black");
            Assert.Equal(InferenceStatus.Error, black.Status);
            Assert.Contains("NaN", black.Error);
            Assert.Null(black.PredictedClass);
            Assert.Equal(-1, black.PredictedIndex);
            Assert.Null(black.Probabilities);
            Assert.Equal(0, black.Confidence);
        }

        [Fact]
        public async Task Bounded_queue_skips_when_full_and_reports_every_item_once()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            using var gate = new ManualResetEventSlim(false);
            var results = new System.Collections.Concurrent.ConcurrentBag<InferenceResult>();
            var pipeline = new InferencePipeline(engine, capacity: 1, workers: 1);
            pipeline.Completed += results.Add;
            pipeline.Start();
            var image = Images.Noise(100, 100, 2);
            Assert.True(pipeline.TrySubmit(new InferenceRequest { ItemId = "1", Loader = () => { gate.Wait(); return image; } }));
            // wait until the worker holds item 1, so item 2 sits in the queue
            var sw = System.Diagnostics.Stopwatch.StartNew();
            while (pipeline.Snapshot().QueueDepth > 0 && sw.ElapsedMilliseconds < 5000) Thread.Sleep(5);
            Assert.True(pipeline.TrySubmit(new InferenceRequest { ItemId = "2", Image = image }));
            Assert.False(pipeline.TrySubmit(new InferenceRequest { ItemId = "3", Image = image }));
            Assert.False(pipeline.TrySubmit(new InferenceRequest { ItemId = "4", Loader = () => throw new IOException("disk gone") }));
            gate.Set();
            pipeline.CompleteAdding();
            var done = pipeline.Completion;
            Assert.Same(done, await Task.WhenAny(done, Task.Delay(30000)));
            var byId = results.ToDictionary(r => r.ItemId);
            Assert.Equal(4, results.Count);
            Assert.Equal(InferenceStatus.Skipped, byId["3"].Status);
            Assert.Null(byId["3"].PredictedClass);
            Assert.NotEqual(InferenceStatus.Error, byId["1"].Status);
            Assert.True(byId["1"].Timings.LoadMs > 0);
            var snap = pipeline.Snapshot();
            Assert.Equal(4, snap.Submitted);
            Assert.True(snap.Skipped >= 1);
            pipeline.Dispose();
        }

        [Fact]
        public async Task Loader_failure_after_a_success_gives_an_error_without_the_previous_class()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            var results = new List<InferenceResult>();
            using var pipeline = new InferencePipeline(engine, capacity: 8, workers: 1);
            pipeline.Completed += r => { lock (results) results.Add(r); };
            pipeline.Start();
            pipeline.TrySubmit(new InferenceRequest { ItemId = "good", Image = Images.Noise(150, 150, 3) });
            pipeline.TrySubmit(new InferenceRequest { ItemId = "broken", Loader = () => throw new InvalidDataException("corrupt file") });
            pipeline.CompleteAdding();
            var done = pipeline.Completion;
            Assert.Same(done, await Task.WhenAny(done, Task.Delay(30000)));
            var broken = results.Single(r => r.ItemId == "broken");
            Assert.Equal(InferenceStatus.Error, broken.Status);
            Assert.Null(broken.PredictedClass);
            Assert.Equal(-1, broken.PredictedIndex);
            Assert.Contains("corrupt file", broken.Error);
            Assert.NotNull(results.Single(r => r.ItemId == "good").PredictedClass);
        }

        [Fact]
        public void Submitting_before_start_is_refused_instead_of_losing_the_item()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            using var pipeline = new InferencePipeline(engine, capacity: 4, workers: 1);
            Assert.Throws<InvalidOperationException>(() => pipeline.TrySubmit(new InferenceRequest { ItemId = "x", Image = Images.Noise(50, 50, 1) }));
            Assert.Throws<InvalidOperationException>(() => { _ = pipeline.Completion; });
            Assert.Equal(0, pipeline.Snapshot().Accepted);
        }

        [Fact]
        public void Model_package_with_wrong_checksum_or_classes_is_refused()
        {
            string copy = _temp.Sub("bad");
            File.Copy(Path.Combine(_package, "model.onnx"), Path.Combine(copy, "model.onnx"));
            var m = ModelManifest.Load(Path.Combine(_package, "manifest.json"));
            m.Model.Sha256 = new string('0', 64);
            m.Save(Path.Combine(copy, "manifest.json"));
            var ex = Assert.Throws<InvalidDataException>(() => OnnxModel.Load(copy));
            Assert.Contains("checksum", ex.Message);
            m = ModelManifest.Load(Path.Combine(_package, "manifest.json"));
            m.ClassNames.RemoveAt(0);
            m.Save(Path.Combine(copy, "manifest.json"));
            Assert.Throws<InvalidDataException>(() => OnnxModel.Load(copy));
            m = ModelManifest.Load(Path.Combine(_package, "manifest.json"));
            m.Model.Inputs[0].Name = "pixels";
            m.Save(Path.Combine(copy, "manifest.json"));
            Assert.Contains("named", Assert.Throws<InvalidDataException>(() => OnnxModel.Load(copy)).Message);
        }

        [Fact]
        public void Only_the_cpu_provider_is_accepted()
        {
            Assert.Throws<NotSupportedException>(() => OnnxModel.Load(_package, new ModelLoadOptions { ExecutionProvider = "CUDA" }));
        }

        [Fact]
        public void Parallel_inference_on_one_session_gives_the_same_answers()
        {
            using var engine = DefectInferenceEngine.Load(_package);
            var images = Enumerable.Range(0, 16).Select(i => Images.Noise(40 + i * 9, 50 + i * 5, i)).ToArray();
            var serial = images.Select(i => engine.Infer(i).Probabilities).ToArray();
            var parallel = new double[images.Length][];
            Parallel.For(0, images.Length * 4, new ParallelOptions { MaxDegreeOfParallelism = 8 }, k =>
            {
                int i = k % images.Length;
                var p = engine.Infer(images[i]).Probabilities;
                Assert.Equal(serial[i], p);
                parallel[i] = p;
            });
            Assert.All(parallel, Assert.NotNull);
        }
    }
}
