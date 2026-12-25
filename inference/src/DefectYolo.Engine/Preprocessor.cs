using System;
using System.Collections.Generic;

namespace DefectYolo.Engine
{
    /// <summary>The model input for one crop: a [tiles, channels, size, size] float32 tensor and its plan.</summary>
    public sealed class PreparedInput
    {
        public TilePlan Plan { get; internal set; }
        /// <summary>NCHW, length = Tiles * Channels * Size * Size.</summary>
        public float[] Tensor { get; internal set; }
        public int Channels { get; internal set; }
        /// <summary>The (possibly shrunk) crop as integer grey, row-major ScaledWidth x ScaledHeight; the crop itself when not shrunk.</summary>
        public byte[] Scaled { get; internal set; }
        public long[] Shape => new long[] { Plan.Tiles.Count, Channels, Plan.TileSize, Plan.TileSize };
    }

    /// <summary>
    /// Implements <see cref="PreprocessSpec"/>. The trainer mirrors every step in Python, and the two must
    /// build bit-identical tensors from the same image.
    /// </summary>
    public static class Preprocessor
    {
        /// <summary>Lower median of the pixel values: the value at 0-based rank (N-1)/2 of the sorted pixels.</summary>
        public static int LowerMedian(byte[] pixels)
        {
            var hist = new long[256];
            foreach (var p in pixels) hist[p]++;
            long rank = (pixels.LongLength - 1) / 2;
            long cumulative = 0;
            for (int v = 0; v < 256; v++)
            {
                cumulative += hist[v];
                if (cumulative > rank) return v;
            }
            return 255;
        }

        public static int PadValueFor(GrayImage image, PreprocessSpec spec) =>
            spec.PadMode == "median" ? LowerMedian(image.Pixels) : spec.PadValue;

        public static TilePlan Plan(GrayImage image, PreprocessSpec spec) =>
            TilePlanner.Plan(image.Width, image.Height, spec, PadValueFor(image, spec));

        /// <summary>The (possibly shrunk) crop for a plan, as integer grey.</summary>
        public static byte[] ScaledPixels(GrayImage image, TilePlan plan) =>
            plan.Downscaled ? AreaResize(image.Pixels, image.Width, image.Height, plan.ScaledWidth, plan.ScaledHeight) : image.Pixels;

        /// <summary>
        /// Grey pixels of one tile (Size x Size, row-major), padded with the plan's pad value outside the crop.
        /// These are exactly the bytes written as training tiles, so training and inference see the same pixels.
        /// </summary>
        public static byte[] TilePixels(byte[] scaled, TilePlan plan, TileRect tile)
        {
            int size = tile.Size, sw = plan.ScaledWidth, sh = plan.ScaledHeight;
            var dst = new byte[size * size];
            byte pad = (byte)plan.PadValue;
            for (int v = 0; v < size; v++)
            {
                int sy = tile.Y + v;
                bool rowInside = sy >= 0 && sy < sh;
                int rowStart = sy * sw;
                for (int u = 0; u < size; u++)
                {
                    int sx = tile.X + u;
                    dst[v * size + u] = rowInside && sx >= 0 && sx < sw ? scaled[rowStart + sx] : pad;
                }
            }
            return dst;
        }

        public static PreparedInput Prepare(GrayImage image, PreprocessSpec spec)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var plan = Plan(image, spec);
            byte[] scaled = ScaledPixels(image, plan);

            int size = plan.TileSize;
            int channels = spec.Channels;
            int plane = size * size;
            var tensor = new float[plan.Tiles.Count * channels * plane];

            // value = (p / Divisor - Mean[c]) / Std[c] in float32, as torchvision ToTensor (byte -> float / 255)
            // followed by Normalize. A lookup table per channel holds the 256 possible values.
            var lut = new float[channels][];
            float divisor = (float)spec.Divisor;
            for (int c = 0; c < channels; c++)
            {
                lut[c] = new float[256];
                float mean = (float)spec.Mean[c], std = (float)spec.Std[c];
                for (int p = 0; p < 256; p++)
                {
                    float x = (float)p / divisor;
                    lut[c][p] = (x - mean) / std;
                }
            }

            for (int t = 0; t < plan.Tiles.Count; t++)
            {
                var tilePixels = TilePixels(scaled, plan, plan.Tiles[t]);
                int baseIndex = t * channels * plane;
                for (int c = 0; c < channels; c++)
                {
                    var table = lut[c];
                    int offset = baseIndex + c * plane;
                    for (int i = 0; i < plane; i++) tensor[offset + i] = table[tilePixels[i]];
                }
            }
            return new PreparedInput { Plan = plan, Tensor = tensor, Channels = channels, Scaled = scaled };
        }

        /// <summary>
        /// Exact pixel-coverage (box) average for downscaling, separable: rows first (kept in double),
        /// then columns, then rounded half up to integer grey. Output pixel o along an axis covers the
        /// input interval [o*in/out, (o+1)*in/out). The accumulation order is fixed (ascending input
        /// index) so that the trainer's Python mirror produces the same bytes.
        /// </summary>
        public static byte[] AreaResize(byte[] src, int w, int h, int ow, int oh)
        {
            if (ow > w || oh > h || ow < 1 || oh < 1) throw new ArgumentException("AreaResize only shrinks, to at least 1 pixel.");
            var wx = Weights(w, ow);
            var wy = Weights(h, oh);
            var tmp = new double[h * ow];
            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                for (int ox = 0; ox < ow; ox++)
                {
                    double acc = 0;
                    var e = wx[ox];
                    for (int k = 0; k < e.Index.Length; k++) acc += e.Weight[k] * src[row + e.Index[k]];
                    tmp[y * ow + ox] = acc;
                }
            }
            var dst = new byte[oh * ow];
            for (int oy = 0; oy < oh; oy++)
            {
                var e = wy[oy];
                for (int ox = 0; ox < ow; ox++)
                {
                    double acc = 0;
                    for (int k = 0; k < e.Index.Length; k++) acc += e.Weight[k] * tmp[e.Index[k] * ow + ox];
                    double r = Math.Floor(acc + 0.5);
                    dst[oy * ow + ox] = (byte)(r < 0 ? 0 : r > 255 ? 255 : r);
                }
            }
            return dst;
        }

        private struct AxisWeights { public int[] Index; public double[] Weight; }

        private static AxisWeights[] Weights(int n, int m)
        {
            var result = new AxisWeights[m];
            for (int o = 0; o < m; o++)
            {
                double start = (double)((long)o * n) / m;
                double end = (double)((long)(o + 1) * n) / m;
                int i0 = (int)Math.Floor(start);
                int i1 = Math.Min(n, (int)Math.Ceiling(end));
                var idx = new List<int>();
                var wt = new List<double>();
                for (int i = i0; i < i1; i++)
                {
                    double cover = Math.Min(end, i + 1) - Math.Max(start, i);
                    if (cover <= 0) continue;
                    idx.Add(i);
                    wt.Add(cover * m / n);
                }
                result[o] = new AxisWeights { Index = idx.ToArray(), Weight = wt.ToArray() };
            }
            return result;
        }
    }
}
