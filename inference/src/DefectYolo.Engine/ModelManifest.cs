using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Newtonsoft.Json.Serialization;

namespace DefectYolo.Engine
{
    /// <summary>
    /// manifest.json of a model package (model.onnx and this file, see docs/CONTRACT.md section 3). Written by the
    /// trainer; the engine refuses a package whose checksum, inputs or outputs do not match it.
    /// The field names are those of manifest schema 1 and must not change: the trainer writes them.
    /// </summary>
    public sealed class ModelManifest
    {
        public const int CurrentSchema = 1;
        public const string TaskClassify = "classify";
        public const string TaskSegment = "segment";
        public const string TaskDetect = "detect";
        public const string PurposeTrained = "trained";

        public int SchemaVersion { get; set; } = CurrentSchema;
        public string Name { get; set; }
        /// <summary>"classify", "segment" (instance segmentation) or "detect" (object detection: boxes and classes).</summary>
        public string Task { get; set; }
        /// <summary>"trained": weights trained on a labelled defect dataset.</summary>
        public string Purpose { get; set; }
        /// <summary>Base checkpoint, e.g. yolo26n-cls.pt.</summary>
        public string Architecture { get; set; }
        /// <summary>Class names in model output order.</summary>
        public List<string> ClassNames { get; set; } = new List<string>();
        public ModelFileInfo Model { get; set; } = new ModelFileInfo();
        public PreprocessSpec Preprocess { get; set; } = new PreprocessSpec();
        public DecisionSettings Decision { get; set; } = new DecisionSettings();
        public DatasetIdentity Dataset { get; set; }
        public TrainingInfo Training { get; set; }
        /// <summary>Package name -> version used for training and export (python, ultralytics, torch, onnx, ...).</summary>
        public Dictionary<string, string> Packages { get; set; } = new Dictionary<string, string>();
        public string CreatedUtc { get; set; }
        public string Notes { get; set; }
        /// <summary>The block the trainer service adds (format "dys-package-1"); null in a package made elsewhere.</summary>
        public PackageInfo Package { get; set; }

        /// <summary>
        /// Top-level blocks that only describe where the model came from. A value of an unexpected type in one of
        /// them is skipped instead of refusing the package; everything the engine computes with stays strict.
        /// </summary>
        private static readonly HashSet<string> InformationalBlocks = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "architecture", "dataset", "training", "packages", "createdUtc", "notes", "package", "name",
        };

        private static readonly JsonSerializerSettings Settings = new JsonSerializerSettings
        {
            ContractResolver = new DefaultContractResolver { NamingStrategy = new CamelCaseNamingStrategy { ProcessDictionaryKeys = false } },
            Formatting = Formatting.Indented,
            NullValueHandling = NullValueHandling.Include,
            Error = (sender, args) =>
            {
                string path = args.ErrorContext.Path ?? "";
                int cut = path.IndexOfAny(new[] { '.', '[' });
                string top = cut < 0 ? path : path.Substring(0, cut);
                if (InformationalBlocks.Contains(top)) args.ErrorContext.Handled = true;
            },
        };

        public static bool IsKnownTask(string task) => task == TaskClassify || task == TaskSegment || task == TaskDetect;

        /// <summary>Segmentation and detection: the model finds regions (instances with a box) and learns from annotations.</summary>
        public static bool FindsRegions(string task) => task == TaskSegment || task == TaskDetect;

        /// <summary>A short word for the task, for people: classification, segmentation, detection.</summary>
        public static string TaskWord(string task) => task == TaskSegment ? "segmentation" : task == TaskDetect ? "detection" : task == TaskClassify ? "classification" : task;

        public static ModelManifest Load(string path)
        {
            var m = Parse(File.ReadAllText(path));
            if (m == null) throw new InvalidDataException("Empty manifest: " + path);
            return m;
        }

        /// <summary>Reads manifest JSON; null for an empty document.</summary>
        public static ModelManifest Parse(string json) => JsonConvert.DeserializeObject<ModelManifest>(json, Settings);

        public void Save(string path) => File.WriteAllText(path, JsonConvert.SerializeObject(this, Settings));

        public string ToJson() => JsonConvert.SerializeObject(this, Settings);

        /// <summary>Checks that do not need the ONNX file; returns problems, empty when fine.</summary>
        public List<string> Validate()
        {
            var problems = new List<string>();
            if (SchemaVersion != CurrentSchema) problems.Add("Unsupported manifest schema " + SchemaVersion + " (expected " + CurrentSchema + ").");
            if (!IsKnownTask(Task)) problems.Add("Unknown task '" + Task + "'.");
            if (Purpose != PurposeTrained) problems.Add("Unknown purpose '" + Purpose + "'.");
            if (ClassNames == null || ClassNames.Count == 0) problems.Add("No class names.");
            if (Model == null || string.IsNullOrWhiteSpace(Model.File)) problems.Add("No model file.");
            if (Model != null && string.IsNullOrWhiteSpace(Model.Sha256)) problems.Add("No model checksum.");
            if (Model != null && (Model.Inputs == null || Model.Inputs.Count != 1)) problems.Add("Exactly one model input is expected.");
            if (Task == TaskSegment && Model != null && (Model.Outputs == null || Model.Outputs.Count < 2)) problems.Add("A segmentation model needs a detection output and a mask-prototype output.");
            if (Task == TaskSegment && Model != null && Model.SegFormat != "end2end" && Model.SegFormat != "raw") problems.Add("Unknown segmentation output format '" + Model.SegFormat + "'.");
            if (Task == TaskDetect && Model != null && (Model.Outputs == null || Model.Outputs.Count < 1)) problems.Add("A detection model needs a box output.");
            if (Task == TaskDetect && Model != null && Model.DetFormat != "end2end" && Model.DetFormat != "raw") problems.Add("Unknown detection output format '" + Model.DetFormat + "'.");
            if (Task == TaskClassify && Model != null && (Model.Outputs == null || Model.Outputs.Count < 1)) problems.Add("A classification model needs a probability output.");
            try { Preprocess?.Validate(); } catch (InvalidOperationException ex) { problems.Add("Preprocessing: " + ex.Message); }
            if (Preprocess == null) problems.Add("No preprocessing definition.");
            if (Decision == null) problems.Add("No decision settings.");
            return problems;
        }
    }

    public sealed class ModelFileInfo
    {
        public string File { get; set; } = "model.onnx";
        public string Sha256 { get; set; }
        public long SizeBytes { get; set; }
        public int Opset { get; set; }
        public List<TensorInfo> Inputs { get; set; } = new List<TensorInfo>();
        public List<TensorInfo> Outputs { get; set; } = new List<TensorInfo>();
        /// <summary>Classification: true when output rows are already probabilities (softmax inside the graph).</summary>
        public bool OutputIsProbability { get; set; }
        /// <summary>Segmentation: "end2end" = [N,K,6+nm] boxes already filtered (x1,y1,x2,y2,score,class,coefs); "raw" = [N,4+nc+nm,A] needing NMS.</summary>
        public string SegFormat { get; set; }
        /// <summary>Segmentation: number of mask coefficients / prototype channels.</summary>
        public int MaskChannels { get; set; }
        /// <summary>Detection: "end2end" = [N,K,6] boxes already filtered (x1,y1,x2,y2,score,class); "raw" = [N,4+nc,A] needing NMS.</summary>
        public string DetFormat { get; set; }
    }

    public sealed class TensorInfo
    {
        public string Name { get; set; }
        /// <summary>-1 for a dynamic dimension.</summary>
        public List<long> Shape { get; set; } = new List<long>();
        public string Type { get; set; } = "float32";
        public override string ToString() => Name + " [" + string.Join(",", Shape) + "] " + Type;
    }

    public sealed class DecisionSettings
    {
        /// <summary>Top-class probability below this flags the prediction as uncertain.</summary>
        public double MinConfidence { get; set; } = 0.5;
        /// <summary>Top-class minus second-class probability below this flags the prediction as uncertain.</summary>
        public double MinMargin { get; set; } = 0.1;
        /// <summary>Segmentation and detection: instances below this score are dropped.</summary>
        public double SegScoreThreshold { get; set; } = 0.25;
        /// <summary>Segmentation and detection (raw format only): NMS IoU threshold.</summary>
        public double SegNmsIou { get; set; } = 0.7;
        /// <summary>Segmentation: mask probability threshold.</summary>
        public double SegMaskThreshold { get; set; } = 0.5;
    }

    public sealed class DatasetIdentity
    {
        public string ProjectName { get; set; }
        public string ExportId { get; set; }
        /// <summary>SHA-256 over the sorted (item id, split) assignment used for training.</summary>
        public string SplitId { get; set; }
        public Dictionary<string, int> ItemsPerSplit { get; set; }
        public Dictionary<string, int> TilesPerSplit { get; set; }
    }

    public sealed class TrainingInfo
    {
        public string RunId { get; set; }
        public int Epochs { get; set; }
        public int EpochsCompleted { get; set; }
        public int ImageSize { get; set; }
        public int Batch { get; set; }
        public string Device { get; set; }
        public int Seed { get; set; }
        public Dictionary<string, double> FinalValMetrics { get; set; }
    }

    /// <summary>The "package" block of a trainer-made manifest (docs/CONTRACT.md section 3).</summary>
    public sealed class PackageInfo
    {
        public const string CurrentFormat = "dys-package-1";

        public string Format { get; set; }
        public string JobId { get; set; }
        public string Model { get; set; }
        public string DatasetName { get; set; }
        public int? DatasetVersion { get; set; }
        public string DatasetSha256 { get; set; }
        public string BaseModel { get; set; }
        /// <summary>The job request's settings, kept as written.</summary>
        public JObject Settings { get; set; }
        public Dictionary<string, string> Trainer { get; set; }
    }
}
