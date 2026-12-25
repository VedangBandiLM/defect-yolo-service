using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.ML.OnnxRuntime;

namespace DefectYolo.Engine
{
    public sealed class ModelLoadOptions
    {
        /// <summary>ONNX Runtime intra-op threads; 0 = ONNX Runtime default (one per physical core).</summary>
        public int IntraOpThreads { get; set; } = 2;
        /// <summary>Busy-wait of idle ONNX Runtime threads. Off by default so the engine does not burn CPU between images.</summary>
        public bool AllowSpinning { get; set; } = false;
        /// <summary>Only the CPU execution provider is built in (package Microsoft.ML.OnnxRuntime).</summary>
        public string ExecutionProvider { get; set; } = "CPU";
    }

    /// <summary>One loaded model package: the verified manifest and an ONNX Runtime session, created once and reused.</summary>
    public sealed class OnnxModel : IDisposable
    {
        public ModelManifest Manifest { get; }
        public string PackageDirectory { get; }
        public string ModelPath { get; }
        public ModelLoadOptions Options { get; }
        public string InputName { get; }
        public IReadOnlyList<string> OutputNames { get; }
        public int[] InputDimensions { get; }
        /// <summary>Time to create the session (file read, graph optimisation), ms.</summary>
        public double SessionCreateMs { get; }
        /// <summary>Time to read and hash the ONNX file, ms.</summary>
        public double ChecksumMs { get; }
        public bool DynamicBatch => InputDimensions.Length > 0 && InputDimensions[0] <= 0;
        public string OrtVersion { get; }
        public string[] AvailableProviders { get; }

        private readonly InferenceSession _session;
        private readonly RunOptions _runOptions = new RunOptions();
        private int _disposed;

        private OnnxModel(string packageDir, ModelManifest manifest, string modelPath, ModelLoadOptions options,
                          InferenceSession session, double createMs, double checksumMs)
        {
            PackageDirectory = packageDir;
            Manifest = manifest;
            ModelPath = modelPath;
            Options = options;
            _session = session;
            SessionCreateMs = createMs;
            ChecksumMs = checksumMs;
            InputName = session.InputMetadata.Keys.First();
            InputDimensions = session.InputMetadata[InputName].Dimensions;
            OutputNames = session.OutputMetadata.Keys.ToList();
            OrtVersion = OrtEnv.Instance().GetVersionString();
            AvailableProviders = OrtEnv.Instance().GetAvailableProviders();
        }

        /// <summary>
        /// Loads a package folder (manifest.json + model file). Refuses it when the manifest is invalid,
        /// the checksum differs, or the session's inputs/outputs do not match the manifest.
        /// </summary>
        public static OnnxModel Load(string packageDir, ModelLoadOptions options = null)
        {
            options = options ?? new ModelLoadOptions();
            if (!string.Equals(options.ExecutionProvider, "CPU", StringComparison.OrdinalIgnoreCase))
                throw new NotSupportedException("Execution provider '" + options.ExecutionProvider + "' is not built in; only CPU is. No silent fallback is made.");

            string manifestPath = Path.Combine(packageDir, "manifest.json");
            if (!File.Exists(manifestPath)) throw new FileNotFoundException("No manifest.json in the model package.", manifestPath);
            var manifest = ModelManifest.Load(manifestPath);
            var problems = manifest.Validate();
            if (problems.Count > 0) throw new InvalidDataException("Model manifest is not usable:\n- " + string.Join("\n- ", problems));

            string modelPath = Path.Combine(packageDir, manifest.Model.File);
            if (!File.Exists(modelPath)) throw new FileNotFoundException("Model file named in the manifest is missing.", modelPath);

            var sw = Stopwatch.StartNew();
            string sha = FileSha256(modelPath);
            double checksumMs = sw.Elapsed.TotalMilliseconds;
            if (!string.Equals(sha, manifest.Model.Sha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Model checksum mismatch: manifest " + manifest.Model.Sha256 + ", file " + sha + ". The package was changed after export.");

            var so = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                IntraOpNumThreads = options.IntraOpThreads,
                InterOpNumThreads = 1,
            };
            so.AddSessionConfigEntry("session.intra_op.allow_spinning", options.AllowSpinning ? "1" : "0");

            sw.Restart();
            InferenceSession session;
            try { session = new InferenceSession(modelPath, so); }
            finally { so.Dispose(); }
            double createMs = sw.Elapsed.TotalMilliseconds;

            var model = new OnnxModel(packageDir, manifest, modelPath, options, session, createMs, checksumMs);
            try
            {
                model.CheckAgainstManifest();
            }
            catch
            {
                model.Dispose();
                throw;
            }
            return model;
        }

        private void CheckAgainstManifest()
        {
            var problems = new List<string>();
            if (_session.InputMetadata.Count != 1) problems.Add("The model has " + _session.InputMetadata.Count + " inputs; one is expected.");
            var expectedIn = Manifest.Model.Inputs[0];
            if (InputName != expectedIn.Name) problems.Add("Input is named '" + InputName + "', manifest says '" + expectedIn.Name + "'.");
            if (!ShapeMatches(InputDimensions, expectedIn.Shape)) problems.Add("Input shape [" + string.Join(",", InputDimensions) + "] differs from manifest [" + string.Join(",", expectedIn.Shape) + "].");
            if (InputDimensions.Length != 4) problems.Add("Input must be 4-D NCHW.");
            else
            {
                int s = Manifest.Preprocess.TileSize;
                if (InputDimensions[1] > 0 && InputDimensions[1] != Manifest.Preprocess.Channels) problems.Add("Model expects " + InputDimensions[1] + " channels, preprocessing makes " + Manifest.Preprocess.Channels + ".");
                if (InputDimensions[2] > 0 && InputDimensions[2] != s) problems.Add("Model input height " + InputDimensions[2] + " differs from tile size " + s + ".");
                if (InputDimensions[3] > 0 && InputDimensions[3] != s) problems.Add("Model input width " + InputDimensions[3] + " differs from tile size " + s + ".");
            }
            foreach (var o in Manifest.Model.Outputs)
            {
                if (!_session.OutputMetadata.ContainsKey(o.Name)) { problems.Add("Output '" + o.Name + "' from the manifest is not in the model."); continue; }
                var dims = _session.OutputMetadata[o.Name].Dimensions;
                if (!ShapeMatches(dims, o.Shape)) problems.Add("Output '" + o.Name + "' shape [" + string.Join(",", dims) + "] differs from manifest [" + string.Join(",", o.Shape) + "].");
            }
            if (Manifest.Task == ModelManifest.TaskClassify)
            {
                var dims = _session.OutputMetadata[Manifest.Model.Outputs[0].Name].Dimensions;
                if (dims.Length != 2 || (dims[1] > 0 && dims[1] != Manifest.ClassNames.Count))
                    problems.Add("Classification output [" + string.Join(",", dims) + "] does not have one column per class (" + Manifest.ClassNames.Count + ").");
            }
            if (problems.Count > 0) throw new InvalidDataException("Model does not match its manifest:\n- " + string.Join("\n- ", problems));
        }

        private static bool ShapeMatches(int[] actual, List<long> expected)
        {
            if (expected == null || actual.Length != expected.Count) return false;
            for (int i = 0; i < actual.Length; i++)
            {
                bool aDyn = actual[i] <= 0, eDyn = expected[i] <= 0;
                if (aDyn != eDyn) return false;
                if (!aDyn && actual[i] != expected[i]) return false;
            }
            return true;
        }

        /// <summary>Output of one Run: tensors copied out of native memory, so nothing native outlives the call.</summary>
        public sealed class RunOutput
        {
            public Dictionary<string, float[]> Data { get; } = new Dictionary<string, float[]>();
            public Dictionary<string, long[]> Shapes { get; } = new Dictionary<string, long[]>();
        }

        /// <summary>
        /// Runs the model on an NCHW batch. With a fixed batch-1 model the tiles are run one by one.
        /// Thread-safe for the CPU execution provider (ONNX Runtime allows concurrent Run on one session).
        /// Run is synchronous: when it returns, all work is done and outputs are in CPU memory.
        /// </summary>
        public RunOutput Run(float[] input, long[] shape)
        {
            if (_disposed != 0) throw new ObjectDisposedException(nameof(OnnxModel));
            if (DynamicBatch || shape[0] == 1) return RunBatch(input, shape);

            // Fixed batch 1: split the tiles and stitch the outputs along dimension 0.
            long per = shape[1] * shape[2] * shape[3];
            var result = new RunOutput();
            var parts = new List<RunOutput>();
            for (int t = 0; t < shape[0]; t++)
            {
                var slice = new float[per];
                Array.Copy(input, t * per, slice, 0, per);
                parts.Add(RunBatch(slice, new long[] { 1, shape[1], shape[2], shape[3] }));
            }
            foreach (var name in parts[0].Data.Keys)
            {
                var s = (long[])parts[0].Shapes[name].Clone();
                s[0] = shape[0];
                int n = parts[0].Data[name].Length;
                var all = new float[n * parts.Count];
                for (int t = 0; t < parts.Count; t++) Array.Copy(parts[t].Data[name], 0, all, t * n, n);
                result.Data[name] = all;
                result.Shapes[name] = s;
            }
            return result;
        }

        private RunOutput RunBatch(float[] input, long[] shape)
        {
            var result = new RunOutput();
            using (var value = OrtValue.CreateTensorValueFromMemory(input, shape))
            using (var outputs = _session.Run(_runOptions, new[] { InputName }, new[] { value }, OutputNames))
            {
                for (int i = 0; i < OutputNames.Count; i++)
                {
                    var o = outputs[i];
                    result.Shapes[OutputNames[i]] = o.GetTensorTypeAndShape().Shape;
                    result.Data[OutputNames[i]] = o.GetTensorDataAsSpan<float>().ToArray();
                }
            }
            return result;
        }

        public static string FileSha256(string path)
        {
            using (var sha = SHA256.Create())
            using (var fs = File.OpenRead(path))
                return GrayImage.Hex(sha.ComputeHash(fs));
        }

        public void Dispose()
        {
            if (System.Threading.Interlocked.Exchange(ref _disposed, 1) != 0) return;
            _runOptions.Dispose();
            _session.Dispose();
        }
    }
}
