using System;
using System.Diagnostics;

namespace DefectYolo.Engine
{
    /// <summary>
    /// Runs one crop through preprocessing, the ONNX model and decoding, timing each stage.
    /// Infer never throws: a failure gives a result with Status = Error and no class, so a caller can
    /// never mistake a stale or partial prediction for a new one. Thread-safe (CPU provider).
    /// No UI dependency: netstandard2.0, so it can also be referenced from .NET Framework 4.8.
    /// </summary>
    public sealed class DefectInferenceEngine : IDisposable
    {
        public OnnxModel Model { get; }
        public ModelManifest Manifest => Model.Manifest;
        private readonly bool _ownsModel;

        public DefectInferenceEngine(OnnxModel model, bool ownsModel = true)
        {
            Model = model ?? throw new ArgumentNullException(nameof(model));
            _ownsModel = ownsModel;
        }

        public static DefectInferenceEngine Load(string packageDir, ModelLoadOptions options = null) =>
            new DefectInferenceEngine(OnnxModel.Load(packageDir, options));

        public InferenceResult Infer(GrayImage image, string itemId = null, string groundTruth = null)
        {
            var result = new InferenceResult
            {
                ItemId = itemId,
                GroundTruth = groundTruth,
                ModelName = Manifest.Name,
                Task = Manifest.Task,
                ExecutionProvider = Model.Options.ExecutionProvider,
            };
            var sw = Stopwatch.StartNew();
            string stage = "preprocessing";
            try
            {
                if (image == null) throw new ArgumentNullException(nameof(image), "No image.");
                result.ImageWidth = image.Width;
                result.ImageHeight = image.Height;

                var input = Preprocessor.Prepare(image, Manifest.Preprocess);
                result.Plan = input.Plan;
                result.Timings.PreprocessMs = Lap(sw);

                stage = "model run";
                var output = Model.Run(input.Tensor, input.Shape);
                result.Timings.ModelRunMs = Lap(sw);

                stage = "postprocessing";
                if (Manifest.Task == ModelManifest.TaskClassify)
                    ClassificationDecoder.Decode(output.Data[Model.Manifest.Model.Outputs[0].Name], Manifest, input.Plan, result);
                else if (Manifest.Task == ModelManifest.TaskDetect)
                    DetectionDecoder.Decode(output, Manifest, input.Plan, result);
                else
                    SegmentationDecoder.Decode(output, Manifest, input.Plan, result);
                result.Timings.PostprocessMs = Lap(sw);
            }
            catch (Exception ex)
            {
                // Clear anything a partial decode may have set: an error result carries no prediction.
                result.Status = InferenceStatus.Error;
                result.Error = stage + " failed: " + ex.GetType().Name + ": " + ex.Message;
                result.PredictedClass = null;
                result.PredictedIndex = -1;
                result.Confidence = 0;
                result.Margin = 0;
                result.TopK.Clear();
                result.Probabilities = null;
                result.Instances.Clear();
                result.Tiles.Clear();
            }
            return result;
        }

        private static double Lap(Stopwatch sw)
        {
            double ms = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            return ms;
        }

        public void Dispose()
        {
            if (_ownsModel) Model.Dispose();
        }
    }
}
