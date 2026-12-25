using System.Collections.Generic;

namespace DefectYolo.Engine
{
    public enum InferenceStatus
    {
        /// <summary>A class was predicted with enough confidence and margin.</summary>
        Ok,
        /// <summary>A class was predicted but below the manifest's confidence or margin threshold.</summary>
        Uncertain,
        /// <summary>Loading or inference failed; no class is given. A previous prediction is never reused.</summary>
        Error,
        /// <summary>The bounded queue was full; the item was not processed.</summary>
        Skipped,
    }

    /// <summary>Durations of one item, in milliseconds, measured with Stopwatch (monotonic, high resolution).</summary>
    public sealed class StageTimings
    {
        /// <summary>Submit to start of processing by a worker (bounded queue wait).</summary>
        public double QueueWaitMs { get; set; }
        /// <summary>Reading and decoding the image file (file replay only; a host that holds the pixels skips it).</summary>
        public double LoadMs { get; set; }
        /// <summary>Tile planning, area resize, padding, normalisation into the float tensor.</summary>
        public double PreprocessMs { get; set; }
        /// <summary>
        /// InferenceSession.Run for all tiles: input binding, graph execution and copying outputs to managed memory.
        /// With the CPU provider there is no device transfer. Not "kernel time".
        /// </summary>
        public double ModelRunMs { get; set; }
        /// <summary>Decoding outputs: probabilities/aggregation or boxes, NMS, masks, tile stitching, decision.</summary>
        public double PostprocessMs { get; set; }
        /// <summary>Preprocess + model run + postprocess: from available pixels to a usable prediction.</summary>
        public double TotalProcessingMs => PreprocessMs + ModelRunMs + PostprocessMs;
        /// <summary>Submit to result available (includes queue wait and load).</summary>
        public double EndToEndMs { get; set; }
    }

    public sealed class ClassScore
    {
        public int ClassIndex { get; set; }
        public string ClassName { get; set; }
        public double Probability { get; set; }
        public override string ToString() => ClassName + " " + Probability.ToString("0.000");
    }

    public sealed class TileOutcome
    {
        public TileRect Tile { get; set; }
        /// <summary>Classification: the tile's best class. Segmentation: class of its best instance, -1 when none.</summary>
        public int TopClass { get; set; }
        public string TopClassName { get; set; }
        public double TopProbability { get; set; }
        public int Detections { get; set; }
        /// <summary>Segmentation and detection: the instances this tile kept after NMS, in tile pixels: x1, y1, x2, y2, score, class.</summary>
        public List<float[]> Boxes { get; set; } = new List<float[]>();
    }

    /// <summary>One instance found by a segmentation or detection model, in original crop pixel coordinates.</summary>
    public sealed class SegInstance
    {
        public int ClassIndex { get; set; }
        public string ClassName { get; set; }
        public double Score { get; set; }
        public int X0 { get; set; }
        public int Y0 { get; set; }
        public int X1 { get; set; }
        public int Y1 { get; set; }
        /// <summary>Mask at original resolution, Width x Height of the crop, row-major. Null for a detection model (a box only).</summary>
        public bool[] Mask { get; set; }
        public int AreaPixels { get; set; }
        /// <summary>The score is below the package's confidence limit (drawn dashed).</summary>
        public bool Uncertain { get; set; }
    }

    public sealed class InferenceResult
    {
        public string ItemId { get; set; }
        /// <summary>Path or description of the image, for display and export.</summary>
        public string Path { get; set; }
        public string ModelName { get; set; }
        public string Task { get; set; }
        /// <summary>Free text naming where the image came from, such as a camera or a folder.</summary>
        public string Source { get; set; }
        public long Sequence { get; set; }
        public InferenceStatus Status { get; set; }
        public string Error { get; set; }
        /// <summary>Null when Status is Error or Skipped.</summary>
        public string PredictedClass { get; set; }
        public int PredictedIndex { get; set; } = -1;
        public double Confidence { get; set; }
        public double Margin { get; set; }
        /// <summary>Why Status is Uncertain.</summary>
        public string UncertainReason { get; set; }
        /// <summary>Segmentation and detection: no instance passed the score threshold.</summary>
        public bool NoInstanceFound { get; set; }
        public List<ClassScore> TopK { get; set; } = new List<ClassScore>();
        /// <summary>Classification: aggregated probability per class, in manifest order.</summary>
        public double[] Probabilities { get; set; }
        public string GroundTruth { get; set; }
        public bool? Correct => GroundTruth == null || PredictedClass == null ? (bool?)null : GroundTruth == PredictedClass;
        public int ImageWidth { get; set; }
        public int ImageHeight { get; set; }
        public TilePlan Plan { get; set; }
        public List<TileOutcome> Tiles { get; set; } = new List<TileOutcome>();
        public List<SegInstance> Instances { get; set; } = new List<SegInstance>();
        public StageTimings Timings { get; set; } = new StageTimings();
        public string PreprocessWarning => Plan?.Warning;
        /// <summary>Execution provider of the session that produced this result, as configured.</summary>
        public string ExecutionProvider { get; set; }
        public int WorkerId { get; set; }
        /// <summary>Host data passed through from the request (not serialised).</summary>
        [Newtonsoft.Json.JsonIgnore] public object Tag { get; set; }

        public static InferenceResult Failed(string itemId, string error) =>
            new InferenceResult { ItemId = itemId, Status = InferenceStatus.Error, Error = error };
    }
}
