using DefectYolo.Engine;
using DefectYolo.Inference.Registry;

namespace DefectYolo.Tests
{
    public class StatusTests
    {
        private static ModelManifest Detect() => new ModelManifest
        {
            Task = ModelManifest.TaskDetect,
            ClassNames = new List<string> { "Hole", "Stain" },
        };

        private static InferenceResult Regions(InferenceStatus status, double confidence, double margin, params double[] scores)
        {
            var r = new InferenceResult { Status = status, Confidence = confidence, Margin = margin };
            for (int i = 0; i < scores.Length; i++)
                r.Instances.Add(new SegInstance { ClassIndex = i, ClassName = i == 0 ? "Hole" : "Stain", Score = scores[i], X1 = 10, Y1 = 10 });
            return r;
        }

        [Fact]
        public void Two_confident_defects_of_different_classes_are_ok()
        {
            // Two real defects, scores 0.91 and 0.90: a margin of 0.01 is not a doubt about either of them.
            var r = Regions(InferenceStatus.Ok, 0.91, 0.01, 0.91, 0.90);
            Assert.Equal("ok", PackageCheck.StatusOf(r, Detect()));
        }

        [Fact]
        public void A_weak_best_region_is_uncertain()
        {
            var r = Regions(InferenceStatus.Uncertain, 0.31, 0.31, 0.31);
            Assert.Equal("uncertain", PackageCheck.StatusOf(r, Detect()));
        }

        [Fact]
        public void No_region_is_nothing_found()
        {
            var r = new InferenceResult { Status = InferenceStatus.Uncertain, NoInstanceFound = true };
            Assert.Equal("nothing_found", PackageCheck.StatusOf(r, Detect()));
        }

        [Fact]
        public void An_engine_error_is_an_error()
        {
            var r = new InferenceResult { Status = InferenceStatus.Error };
            Assert.Equal("error", PackageCheck.StatusOf(r, Detect()));
        }
    }
}
