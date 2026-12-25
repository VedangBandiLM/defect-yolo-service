using System;
using System.Collections.Generic;
using System.Globalization;

namespace DefectYolo.Engine
{
    /// <summary>One model-input window, in coordinates of the (possibly scaled) crop.</summary>
    public struct TileRect
    {
        public int Index;
        /// <summary>Top-left of the window; negative when the crop is smaller than a tile (it is then centred and padded).</summary>
        public int X;
        public int Y;
        public int Size;

        public override string ToString() => string.Format(CultureInfo.InvariantCulture, "#{0} ({1},{2}) {3}px", Index, X, Y, Size);
    }

    /// <summary>
    /// Where the tiles of one crop go and whether the crop had to be shrunk. Built by
    /// <see cref="TilePlanner"/>; mirrored exactly by the trainer's Python code.
    /// </summary>
    public sealed class TilePlan
    {
        public int SourceWidth { get; internal set; }
        public int SourceHeight { get; internal set; }
        /// <summary>1 = native pixels; below 1 = the crop was shrunk.</summary>
        public double ScaleFactor { get; internal set; }
        public int ScaledWidth { get; internal set; }
        public int ScaledHeight { get; internal set; }
        public int TileSize { get; internal set; }
        public int PadValue { get; internal set; }
        public List<TileRect> Tiles { get; } = new List<TileRect>();
        public string Mode { get; internal set; }

        public bool Downscaled => ScaledWidth != SourceWidth || ScaledHeight != SourceHeight;

        /// <summary>Null when the crop keeps its native pixels; otherwise a warning to show to the user.</summary>
        public string Warning
        {
            get
            {
                if (!Downscaled) return null;
                double f = (double)SourceWidth / ScaledWidth;
                return string.Format(CultureInfo.InvariantCulture,
                    "Crop {0}x{1} was shrunk to {2}x{3} (factor 1/{4:0.##}) to fit {5}. Details narrower than about {4:0.#} original pixels may disappear.",
                    SourceWidth, SourceHeight, ScaledWidth, ScaledHeight, f,
                    Mode == PreprocessSpec.ModeTile ? "the tile limit" : "one tile");
            }
        }

        public string Describe() => string.Format(CultureInfo.InvariantCulture,
            "{0}x{1} -> {2} tile(s) of {3}px{4}", SourceWidth, SourceHeight, Tiles.Count, TileSize,
            Downscaled ? string.Format(CultureInfo.InvariantCulture, ", shrunk to {0}x{1}", ScaledWidth, ScaledHeight) : ", native scale");
    }

    public static class TilePlanner
    {
        /// <summary>Number of windows of size s with at least overlap o needed to cover length l.</summary>
        public static int CountAlong(int length, int size, int overlap)
        {
            if (length <= size) return 1;
            int step = size - overlap;
            return (length - overlap + step - 1) / step;
        }

        /// <summary>Window starts along one axis: centred single window, or n windows spread evenly from 0 to length-size.</summary>
        public static int[] Positions(int length, int size, int n)
        {
            var p = new int[n];
            if (n == 1)
            {
                p[0] = length <= size ? -((size - length) / 2) : 0;
                return p;
            }
            for (int i = 0; i < n; i++)
                p[i] = (int)Math.Floor((double)(i * (length - size)) / (n - 1) + 0.5);
            return p;
        }

        /// <summary>The scaled size for step k of the shrinking search: s = 1 / (1 + 0.05k), rounded half up, at least 1.</summary>
        public static int ScaledLength(int length, int k)
        {
            double s = 1.0 / (1.0 + 0.05 * k);
            return Math.Max(1, (int)Math.Floor(length * s + 0.5));
        }

        public static TilePlan Plan(int width, int height, PreprocessSpec spec, int padValue)
        {
            spec.Validate();
            int size = spec.TileSize;
            var plan = new TilePlan { SourceWidth = width, SourceHeight = height, TileSize = size, PadValue = padValue, Mode = spec.Mode };

            int sw, sh;
            if (spec.Mode == PreprocessSpec.ModeLetterbox)
            {
                double s = Math.Min(1.0, Math.Min((double)size / width, (double)size / height));
                sw = Math.Min(size, Math.Max(1, (int)Math.Floor(width * s + 0.5)));
                sh = Math.Min(size, Math.Max(1, (int)Math.Floor(height * s + 0.5)));
            }
            else
            {
                int k = 0;
                while (true)
                {
                    sw = ScaledLength(width, k);
                    sh = ScaledLength(height, k);
                    int n = CountAlong(sw, size, spec.Overlap) * CountAlong(sh, size, spec.Overlap);
                    if (n <= spec.MaxTiles) break;
                    if (++k > 100000) throw new InvalidOperationException("No tiling found for " + width + "x" + height + ".");
                }
            }

            plan.ScaledWidth = sw;
            plan.ScaledHeight = sh;
            plan.ScaleFactor = Math.Min((double)sw / width, (double)sh / height);

            int nx = spec.Mode == PreprocessSpec.ModeLetterbox ? 1 : CountAlong(sw, size, spec.Overlap);
            int ny = spec.Mode == PreprocessSpec.ModeLetterbox ? 1 : CountAlong(sh, size, spec.Overlap);
            var xs = Positions(sw, size, nx);
            var ys = Positions(sh, size, ny);
            int index = 0;
            foreach (int y in ys)
                foreach (int x in xs)
                    plan.Tiles.Add(new TileRect { Index = index++, X = x, Y = y, Size = size });
            return plan;
        }
    }
}
