using System;
using System.Collections.Generic;
using System.Linq;

namespace DefectYolo.Engine
{
    /// <summary>
    /// Decodes an Ultralytics object-detection export (boxes and classes, no masks) and maps the boxes back to
    /// the original crop.
    ///
    /// Verified export layout (ultralytics 8.4.251, yolo26n and yolo11n, dynamic=True):
    ///   output0 [tiles, 4 + classes, anchors]: cx, cy, w, h in tile pixels, then class scores (already sigmoid).
    /// This "raw" layout needs NMS here, done as Ultralytics does it (score &gt; threshold, class-aware greedy NMS).
    /// An "end2end" layout [tiles, K, 6] (x1, y1, x2, y2, score, class) is also accepted.
    ///
    /// A crop cut into overlapping tiles can show one defect in two tiles: boxes of the same class from
    /// different tiles that overlap by more than 30 % of the smaller one become one box (their union, the
    /// higher score), like the segmentation decoder does with masks.
    /// </summary>
    public static class DetectionDecoder
    {
        private sealed class ScaledBox
        {
            public int Class;
            public double Score;
            public double X0, Y0, X1, Y1; // in the (possibly shrunk) crop
            public HashSet<int> Tiles = new HashSet<int>();
            public double Area => Math.Max(0, X1 - X0) * Math.Max(0, Y1 - Y0);
        }

        public static void Decode(OnnxModel.RunOutput output, ModelManifest manifest, TilePlan plan, InferenceResult result)
        {
            var m = manifest.Model;
            string detName = m.Outputs[0].Name;
            float[] det = output.Data[detName];
            long[] detShape = output.Shapes[detName];
            int classes = manifest.ClassNames.Count;
            var d = manifest.Decision;
            int sw = plan.ScaledWidth, sh = plan.ScaledHeight;

            var boxes = new List<ScaledBox>();
            result.Tiles = new List<TileOutcome>();
            for (int t = 0; t < plan.Tiles.Count; t++)
            {
                var kept = m.DetFormat == "end2end"
                    ? SegmentationDecoder.FromEnd2End(det, detShape, t, classes, 0, d.SegScoreThreshold)
                    : SegmentationDecoder.FromRaw(det, detShape, t, classes, 0, (float)d.SegScoreThreshold, (float)d.SegNmsIou);
                var tile = plan.Tiles[t];
                foreach (var c in kept)
                {
                    // tile pixels -> crop pixels, cut to the crop (a tile can reach into the padding)
                    double x0 = Math.Max(0, tile.X + c.X1), y0 = Math.Max(0, tile.Y + c.Y1);
                    double x1 = Math.Min(sw, tile.X + c.X2), y1 = Math.Min(sh, tile.Y + c.Y2);
                    if (x1 - x0 < 0.5 || y1 - y0 < 0.5) continue;
                    var b = new ScaledBox { Class = c.Class, Score = c.Score, X0 = x0, Y0 = y0, X1 = x1, Y1 = y1 };
                    b.Tiles.Add(t);
                    boxes.Add(b);
                }
                var best = kept.OrderByDescending(k => k.Score).FirstOrDefault();
                result.Tiles.Add(new TileOutcome
                {
                    Tile = tile,
                    Detections = kept.Count,
                    TopClass = best?.Class ?? -1,
                    TopClassName = best != null ? manifest.ClassNames[best.Class] : null,
                    TopProbability = best?.Score ?? 0,
                    Boxes = kept.Select(k => new[] { k.X1, k.Y1, k.X2, k.Y2, k.Score, k.Class }).ToList(),
                });
            }

            result.Instances = MergeAcrossTiles(boxes).Select(b => ToOriginal(b, plan, manifest)).Where(i => i.AreaPixels > 0)
                                                      .OrderByDescending(i => i.Score).ToList();
            SegmentationDecoder.Decide(result, manifest);
        }

        private static List<ScaledBox> MergeAcrossTiles(List<ScaledBox> list)
        {
            var result = new List<ScaledBox>();
            foreach (var b in list.OrderByDescending(x => x.Score))
            {
                ScaledBox target = null;
                foreach (var r in result)
                {
                    if (r.Class != b.Class || r.Tiles.Overlaps(b.Tiles)) continue; // one tile's boxes were already settled by NMS
                    double iw = Math.Min(r.X1, b.X1) - Math.Max(r.X0, b.X0), ih = Math.Min(r.Y1, b.Y1) - Math.Max(r.Y0, b.Y0);
                    if (iw <= 0 || ih <= 0) continue;
                    if (iw * ih > 0.3 * Math.Min(r.Area, b.Area)) { target = r; break; }
                }
                if (target == null) { result.Add(b); continue; }
                target.X0 = Math.Min(target.X0, b.X0); target.Y0 = Math.Min(target.Y0, b.Y0);
                target.X1 = Math.Max(target.X1, b.X1); target.Y1 = Math.Max(target.Y1, b.Y1);
                target.Score = Math.Max(target.Score, b.Score);
                target.Tiles.UnionWith(b.Tiles);
            }
            return result;
        }

        private static SegInstance ToOriginal(ScaledBox b, TilePlan plan, ModelManifest manifest)
        {
            int w = plan.SourceWidth, h = plan.SourceHeight;
            double fx = plan.Downscaled ? (double)w / plan.ScaledWidth : 1, fy = plan.Downscaled ? (double)h / plan.ScaledHeight : 1;
            int x0 = Math.Max(0, (int)Math.Floor(b.X0 * fx)), y0 = Math.Max(0, (int)Math.Floor(b.Y0 * fy));
            int x1 = Math.Min(w, (int)Math.Ceiling(b.X1 * fx)), y1 = Math.Min(h, (int)Math.Ceiling(b.Y1 * fy));
            int area = Math.Max(0, x1 - x0) * Math.Max(0, y1 - y0);
            return new SegInstance
            {
                ClassIndex = b.Class,
                ClassName = manifest.ClassNames[b.Class],
                Score = b.Score,
                X0 = x0, Y0 = y0, X1 = x1, Y1 = y1,
                AreaPixels = area,
                Mask = null,
            };
        }
    }
}
