using System.IO.Compression;
using System.Text;
using System.Text.Json;
using DefectYolo.Engine;
using DefectYolo.Inference.Registry;

namespace DefectYolo.Tests
{
    /// <summary>A temporary folder removed at the end of the test.</summary>
    public sealed class TempDir : IDisposable
    {
        public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "defect-yolo-tests", Guid.NewGuid().ToString("N"));

        public TempDir() => Directory.CreateDirectory(Path);

        public string Sub(string name)
        {
            string p = System.IO.Path.Combine(Path, name);
            Directory.CreateDirectory(p);
            return p;
        }

        public void Dispose()
        {
            for (int attempt = 0; attempt < 5; attempt++)
            {
                try { if (Directory.Exists(Path)) Directory.Delete(Path, true); return; }
                catch (IOException) { Thread.Sleep(100); }
                catch (UnauthorizedAccessException) { Thread.Sleep(100); }
            }
        }
    }

    /// <summary>The synthetic models made by tests/assets/make_models.py, and manifests that describe them.</summary>
    public static class Assets
    {
        public static string Dir => Path.Combine(AppContext.BaseDirectory, "assets");
        public static string ClassifyOnnx => Path.Combine(Dir, "classify.onnx");
        public static string DetectOnnx => Path.Combine(Dir, "detect.onnx");

        public static readonly string[] ClassifyClasses = { "Dark", "Mid", "Bright" };
        public static readonly string[] DetectClasses = { "Dark", "Bright" };

        /// <summary>Probabilities of the synthetic classifier for a tile whose mean value is m (0..1), in float32 like the graph.</summary>
        public static double[] ClassifyProbabilities(float m)
        {
            float[] logits = { -20f * m + 7f, 0f, 20f * m - 13f };
            double max = logits.Max();
            var e = logits.Select(l => Math.Exp(l - max)).ToArray();
            double sum = e.Sum();
            return e.Select(v => v / sum).ToArray();
        }

        public static ModelManifest ClassifyManifest(int tileSize = 32, int overlap = 8, int maxTiles = 16)
        {
            var bytes = File.ReadAllBytes(ClassifyOnnx);
            return new ModelManifest
            {
                Name = "synthetic-classify",
                Task = ModelManifest.TaskClassify,
                Purpose = ModelManifest.PurposeTrained,
                Architecture = "synthetic",
                ClassNames = ClassifyClasses.ToList(),
                Model = new ModelFileInfo
                {
                    File = "model.onnx",
                    Sha256 = OnnxModel.FileSha256(ClassifyOnnx),
                    SizeBytes = bytes.Length,
                    Opset = 17,
                    Inputs = { new TensorInfo { Name = "images", Shape = { -1, 3, -1, -1 } } },
                    Outputs = { new TensorInfo { Name = "output0", Shape = { -1, 3 } } },
                    OutputIsProbability = true,
                },
                Preprocess = new PreprocessSpec { TileSize = tileSize, Overlap = overlap, MaxTiles = maxTiles },
                Decision = new DecisionSettings(),
                CreatedUtc = "2026-12-25T00:00:00Z",
            };
        }

        public static ModelManifest DetectManifest(int overlap = 16, int maxTiles = 16)
        {
            var bytes = File.ReadAllBytes(DetectOnnx);
            return new ModelManifest
            {
                Name = "synthetic-detect",
                Task = ModelManifest.TaskDetect,
                Purpose = ModelManifest.PurposeTrained,
                Architecture = "synthetic",
                ClassNames = DetectClasses.ToList(),
                Model = new ModelFileInfo
                {
                    File = "model.onnx",
                    Sha256 = OnnxModel.FileSha256(DetectOnnx),
                    SizeBytes = bytes.Length,
                    Opset = 17,
                    Inputs = { new TensorInfo { Name = "images", Shape = { -1, 3, 64, 64 } } },
                    Outputs = { new TensorInfo { Name = "output0", Shape = { -1, 6, 16 } } },
                    DetFormat = "raw",
                },
                Preprocess = new PreprocessSpec { TileSize = 64, Overlap = overlap, MaxTiles = maxTiles },
                Decision = new DecisionSettings(),
                CreatedUtc = "2026-12-25T00:00:00Z",
            };
        }

        /// <summary>Writes manifest.json and model.onnx into <paramref name="dir"/> and returns it.</summary>
        public static string PackageFolder(string dir, ModelManifest manifest, string onnxPath)
        {
            Directory.CreateDirectory(dir);
            File.Copy(onnxPath, Path.Combine(dir, "model.onnx"), true);
            manifest.Save(Path.Combine(dir, "manifest.json"));
            return dir;
        }
    }

    /// <summary>Small synthetic grey images.</summary>
    public static class Images
    {
        public static GrayImage Uniform(int w, int h, byte value)
        {
            var px = new byte[w * h];
            Array.Fill(px, value);
            return new GrayImage(w, h, px);
        }

        public static GrayImage Noise(int w, int h, int seed)
        {
            var px = new byte[w * h];
            new Random(seed).NextBytes(px);
            return new GrayImage(w, h, px);
        }

        /// <summary>A grey background with a filled rectangle [x0, x1) x [y0, y1).</summary>
        public static GrayImage Spot(int w, int h, byte background, int x0, int y0, int x1, int y1, byte value)
        {
            var px = new byte[w * h];
            Array.Fill(px, background);
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) px[y * w + x] = value;
            return new GrayImage(w, h, px);
        }
    }

    /// <summary>Minimal PNG and BMP writers, so the tests can make images without any library.</summary>
    public static class Encoders
    {
        private static readonly uint[] CrcTable = MakeCrcTable();

        private static uint[] MakeCrcTable()
        {
            var t = new uint[256];
            for (uint n = 0; n < 256; n++)
            {
                uint c = n;
                for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                t[n] = c;
            }
            return t;
        }

        private static uint Crc(byte[] data, int offset, int count)
        {
            uint c = 0xFFFFFFFFu;
            for (int i = offset; i < offset + count; i++) c = CrcTable[(c ^ data[i]) & 0xFF] ^ (c >> 8);
            return c ^ 0xFFFFFFFFu;
        }

        private static void Chunk(Stream s, string type, byte[] data)
        {
            var buf = new byte[8 + data.Length + 4];
            WriteBE(buf, 0, (uint)data.Length);
            Encoding.ASCII.GetBytes(type, 0, 4, buf, 4);
            Array.Copy(data, 0, buf, 8, data.Length);
            WriteBE(buf, 8 + data.Length, Crc(buf, 4, 4 + data.Length));
            s.Write(buf, 0, buf.Length);
        }

        private static void WriteBE(byte[] b, int o, uint v)
        {
            b[o] = (byte)(v >> 24); b[o + 1] = (byte)(v >> 16); b[o + 2] = (byte)(v >> 8); b[o + 3] = (byte)v;
        }

        /// <summary>
        /// A PNG from raw scanlines (no filter bytes). colourType: 0 grey, 2 RGB, 3 palette, 6 RGBA.
        /// <paramref name="palette"/> holds RGB triples for colour type 3.
        /// </summary>
        public static byte[] Png(int width, int height, int colourType, int bitDepth, byte[] scanlines, byte[] palette = null)
        {
            int channels = colourType switch { 0 => 1, 2 => 3, 3 => 1, 6 => 4, _ => throw new ArgumentException("colour type") };
            int rowBytes = width * channels * bitDepth / 8;
            if (scanlines.Length != rowBytes * height) throw new ArgumentException("scanline length");
            using var ms = new MemoryStream();
            ms.Write(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
            var ihdr = new byte[13];
            WriteBE(ihdr, 0, (uint)width);
            WriteBE(ihdr, 4, (uint)height);
            ihdr[8] = (byte)bitDepth; ihdr[9] = (byte)colourType;
            Chunk(ms, "IHDR", ihdr);
            if (palette != null) Chunk(ms, "PLTE", palette);
            using (var raw = new MemoryStream())
            {
                using (var z = new ZLibStream(raw, CompressionLevel.Optimal, leaveOpen: true))
                    for (int y = 0; y < height; y++)
                    {
                        z.WriteByte(0);
                        z.Write(scanlines, y * rowBytes, rowBytes);
                    }
                Chunk(ms, "IDAT", raw.ToArray());
            }
            Chunk(ms, "IEND", Array.Empty<byte>());
            return ms.ToArray();
        }

        public static byte[] PngGrey(GrayImage image) => Png(image.Width, image.Height, 0, 8, image.Pixels);

        /// <summary>A BMP, bottom-up: 24-bit from BGR triples, or 8-bit with a grey palette when <paramref name="bgr"/> is null.</summary>
        public static byte[] Bmp(int width, int height, byte[] bgr = null, byte[] grey = null)
        {
            bool indexed = bgr == null;
            int bpp = indexed ? 8 : 24;
            int stride = (width * bpp / 8 + 3) & ~3;
            int paletteBytes = indexed ? 256 * 4 : 0;
            int offset = 14 + 40 + paletteBytes;
            int size = offset + stride * height;
            var b = new byte[size];
            b[0] = (byte)'B'; b[1] = (byte)'M';
            BitConverter.GetBytes(size).CopyTo(b, 2);
            BitConverter.GetBytes(offset).CopyTo(b, 10);
            BitConverter.GetBytes(40).CopyTo(b, 14);
            BitConverter.GetBytes(width).CopyTo(b, 18);
            BitConverter.GetBytes(height).CopyTo(b, 22);
            BitConverter.GetBytes((short)1).CopyTo(b, 26);
            BitConverter.GetBytes((short)bpp).CopyTo(b, 28);
            BitConverter.GetBytes(stride * height).CopyTo(b, 34);
            if (indexed)
            {
                BitConverter.GetBytes(256).CopyTo(b, 46);
                for (int i = 0; i < 256; i++) { b[54 + 4 * i] = (byte)i; b[55 + 4 * i] = (byte)i; b[56 + 4 * i] = (byte)i; }
            }
            for (int y = 0; y < height; y++)
            {
                int row = offset + (height - 1 - y) * stride;
                if (indexed) Array.Copy(grey, y * width, b, row, width);
                else Array.Copy(bgr, y * width * 3, b, row, width * 3);
            }
            return b;
        }
    }

    /// <summary>Builds package zips for the import tests, with check.json answers made by the engine itself.</summary>
    public sealed class PackageBuilder
    {
        public ModelManifest Manifest { get; set; }
        public string OnnxPath { get; set; }
        public List<(string Id, GrayImage Image)> CheckImages { get; } = new();
        public bool IncludeCheck { get; set; } = true;
        public bool IncludeReport { get; set; } = true;
        /// <summary>Changes check.json before it is written.</summary>
        public Action<CheckFile> EditCheck { get; set; }
        /// <summary>Extra zip entries, name to bytes.</summary>
        public Dictionary<string, byte[]> Extra { get; } = new();
        /// <summary>Replaces model.onnx in the zip (the manifest keeps its checksum).</summary>
        public byte[] OnnxOverride { get; set; }

        public static PackageBuilder Classify(int images = 6)
        {
            var b = new PackageBuilder { Manifest = Assets.ClassifyManifest(), OnnxPath = Assets.ClassifyOnnx };
            byte[] levels = { 40, 70, 120, 140, 200, 230, 90, 180 };
            for (int i = 0; i < images; i++)
                b.CheckImages.Add(("c" + i.ToString("00"), Images.Uniform(20 + 7 * i, 30 + 5 * i, levels[i % levels.Length])));
            return b;
        }

        public static PackageBuilder Detect()
        {
            var b = new PackageBuilder { Manifest = Assets.DetectManifest(), OnnxPath = Assets.DetectOnnx };
            b.CheckImages.Add(("d00", Images.Spot(64, 64, 128, 20, 36, 26, 42, 0)));
            b.CheckImages.Add(("d01", Images.Spot(100, 64, 128, 40, 10, 46, 16, 30)));
            b.CheckImages.Add(("d02", Images.Uniform(50, 40, 128)));
            b.CheckImages.Add(("d03", Images.Spot(70, 90, 120, 5, 60, 9, 64, 255)));
            return b;
        }

        /// <summary>The check.json the trainer would write, computed with the engine on a temporary package folder.</summary>
        public CheckFile MakeCheck()
        {
            using var t = new TempDir();
            Assets.PackageFolder(t.Path, Manifest, OnnxPath);
            using var engine = DefectInferenceEngine.Load(t.Path);
            var check = new CheckFile { Format = CheckFile.CurrentFormat, OnnxSha256 = Manifest.Model.Sha256, Items = new List<CheckItem>() };
            foreach (var (id, image) in CheckImages)
            {
                var r = engine.Infer(image, id);
                Assert.NotEqual(InferenceStatus.Error, r.Status);
                bool regions = ModelManifest.FindsRegions(Manifest.Task);
                double[] scores = regions ? new double[Manifest.ClassNames.Count] : r.Probabilities;
                if (regions) foreach (var i in r.Instances) scores[i.ClassIndex] = Math.Max(scores[i.ClassIndex], i.Score);
                check.Items.Add(new CheckItem
                {
                    Id = id,
                    File = "check/" + id + ".png",
                    Status = PackageCheck.StatusOf(r, Manifest),
                    Predicted = r.PredictedClass ?? "",
                    Confidence = r.PredictedClass == null ? 0 : r.Confidence,
                    Scores = scores.ToList(),
                    Regions = PackageCheck.RegionsOf(r),
                });
            }
            return check;
        }

        public byte[] BuildZip()
        {
            CheckFile check = IncludeCheck ? MakeCheck() : null;
            if (check != null) EditCheck?.Invoke(check);
            using var ms = new MemoryStream();
            using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
            {
                Add(zip, "manifest.json", Encoding.UTF8.GetBytes(Manifest.ToJson()));
                Add(zip, "model.onnx", OnnxOverride ?? File.ReadAllBytes(OnnxPath));
                if (IncludeReport)
                    Add(zip, "report.json", Encoding.UTF8.GetBytes("{\"format\":\"dys-report-1\",\"task\":\"" + Manifest.Task +
                        "\",\"test\":{\"items\":" + CheckImages.Count + ",\"accuracy\":1.0,\"perClass\":[],\"confusion\":{}},\"warnings\":[]}"));
                if (check != null)
                {
                    Add(zip, "check.json", JsonSerializer.SerializeToUtf8Bytes(check, JsonFiles.Options));
                    foreach (var (id, image) in CheckImages) Add(zip, "check/" + id + ".png", Encoders.PngGrey(image));
                }
                foreach (var kv in Extra) Add(zip, kv.Key, kv.Value);
            }
            return ms.ToArray();
        }

        public static void Add(ZipArchive zip, string name, byte[] data)
        {
            var e = zip.CreateEntry(name, CompressionLevel.Fastest);
            using var s = e.Open();
            s.Write(data, 0, data.Length);
        }

        public static byte[] Zip(params (string Name, byte[] Data)[] entries)
        {
            using var ms = new MemoryStream();
            using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
                foreach (var (name, data) in entries) Add(zip, name, data);
            return ms.ToArray();
        }
    }
}
