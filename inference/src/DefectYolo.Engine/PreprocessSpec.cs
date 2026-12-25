using System;
using Newtonsoft.Json;

namespace DefectYolo.Engine
{
    /// <summary>
    /// How a grey crop becomes the model's input tensor. The trainer implements the same spec in Python for
    /// training data and for the package check; it is stored in every model manifest, so the two sides cannot
    /// drift silently. inference/README.md summarises the rules.
    /// </summary>
    public sealed class PreprocessSpec
    {
        public const string ModeTile = "tile";
        public const string ModeLetterbox = "letterbox";

        /// <summary>Version of this definition; bump when the algorithm changes.</summary>
        [JsonProperty("version")] public int Version { get; set; } = 1;

        /// <summary>
        /// "tile": the crop keeps its native pixel scale; a crop larger than one tile is covered by
        /// overlapping tiles. It is only downscaled when more than MaxTiles tiles would be needed.
        /// "letterbox": the whole crop is shrunk (never enlarged) to fit one tile.
        /// </summary>
        [JsonProperty("mode")] public string Mode { get; set; } = ModeTile;

        /// <summary>Square model input side in pixels (the Ultralytics imgsz).</summary>
        [JsonProperty("tileSize")] public int TileSize { get; set; } = 224;

        /// <summary>Minimum overlap between neighbouring tiles, in pixels of the (possibly scaled) crop.</summary>
        [JsonProperty("overlap")] public int Overlap { get; set; } = 32;

        /// <summary>Most tiles per crop in tile mode; above it the crop is downscaled (and reported).</summary>
        [JsonProperty("maxTiles")] public int MaxTiles { get; set; } = 16;

        /// <summary>"median": pad with the crop's lower median grey value; "constant": pad with PadValue.</summary>
        [JsonProperty("padMode")] public string PadMode { get; set; } = "median";

        [JsonProperty("padValue")] public int PadValue { get; set; } = 114;

        /// <summary>Downscaling filter: "area" (exact pixel-coverage average). Upscaling never happens.</summary>
        [JsonProperty("resize")] public string Resize { get; set; } = "area";

        /// <summary>Grey is replicated into this many channels (3 for Ultralytics pretrained weights).</summary>
        [JsonProperty("channels")] public int Channels { get; set; } = 3;

        /// <summary>
        /// value = (pixel / Divisor - Mean[c]) / Std[c], every step in float32, exactly as torchvision
        /// ToTensor + Normalize and the Ultralytics predictor compute it. Ultralytics YOLO: 255, 0, 1.
        /// </summary>
        [JsonProperty("divisor")] public double Divisor { get; set; } = 255.0;
        [JsonProperty("mean")] public double[] Mean { get; set; } = { 0, 0, 0 };
        [JsonProperty("std")] public double[] Std { get; set; } = { 1, 1, 1 };

        /// <summary>Classification over several tiles: "mean" or "max" of the per-tile class probabilities.</summary>
        [JsonProperty("tileAggregation")] public string TileAggregation { get; set; } = "mean";

        public void Validate()
        {
            if (Mode != ModeTile && Mode != ModeLetterbox) throw new InvalidOperationException("Unknown preprocessing mode '" + Mode + "'.");
            if (TileSize < 32 || TileSize > 2048 || TileSize % 32 != 0) throw new InvalidOperationException("Tile size must be a multiple of 32 between 32 and 2048.");
            if (Overlap < 0 || Overlap >= TileSize / 2) throw new InvalidOperationException("Overlap must be at least 0 and less than half the tile size.");
            if (MaxTiles < 1 || MaxTiles > 256) throw new InvalidOperationException("MaxTiles must be between 1 and 256.");
            if (PadMode != "median" && PadMode != "constant") throw new InvalidOperationException("Unknown pad mode '" + PadMode + "'.");
            if (PadValue < 0 || PadValue > 255) throw new InvalidOperationException("Pad value must be 0..255.");
            if (Resize != "area") throw new InvalidOperationException("Only the 'area' resize is implemented.");
            if (Channels != 1 && Channels != 3) throw new InvalidOperationException("Channels must be 1 or 3.");
            if (Mean == null || Std == null || Mean.Length != Channels || Std.Length != Channels) throw new InvalidOperationException("Mean and Std need one value per channel.");
            foreach (var s in Std) if (s == 0) throw new InvalidOperationException("Std must not be 0.");
            if (!(Divisor > 0)) throw new InvalidOperationException("Divisor must be positive.");
            if (TileAggregation != "mean" && TileAggregation != "max") throw new InvalidOperationException("Tile aggregation must be 'mean' or 'max'.");
        }

        public PreprocessSpec Clone() => JsonConvert.DeserializeObject<PreprocessSpec>(JsonConvert.SerializeObject(this));

        public override string ToString() =>
            Mode == ModeTile
                ? $"tile {TileSize}px, overlap {Overlap}px, max {MaxTiles} tiles, pad {PadMode}, no upscaling"
                : $"letterbox {TileSize}px, pad {PadMode}, no upscaling";
    }
}
