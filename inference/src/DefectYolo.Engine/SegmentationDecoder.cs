using System;
using System.Collections.Generic;
using System.Linq;

namespace DefectYolo.Engine
{
    /// <summary>
    /// Decodes an Ultralytics instance-segmentation export and maps the instances back to the
    /// original crop.
    ///
    /// Verified export layout (ultralytics 8.4.251, yolo26n-seg and yolo11n-seg, dynamic=True):
    ///   output0 [tiles, 4 + classes + maskChannels, anchors]: cx, cy, w, h in tile pixels,
    ///           class scores (already sigmoid), mask coefficients;
    ///   output1 [tiles, maskChannels, S/4, S/4]: mask prototypes.
    /// This "raw" layout needs NMS here. An "end2end" layout [tiles, K, 6 + maskChannels]
    /// (x1, y1, x2, y2, score, class, coefficients) is also accepted.
    ///
    /// Masks follow Ultralytics ops.process_mask: coefficients x prototypes at prototype resolution,
    /// zero outside the box (crop_mask), bilinear upsampling (align_corners = false) to the tile, then
    /// a threshold on the logit (0.5 probability = logit 0).
    /// </summary>
    public static class SegmentationDecoder
    {
        public const int MaxCandidates = 30000;
        public const int MaxDetectionsPerTile = 300;
        private const float ClassOffset = 7680f; // Ultralytics max_wh: separates classes for class-aware NMS

        internal sealed class Candidate
        {
            public int Tile;
            public int Class;
            public float Score;
            public float X1, Y1, X2, Y2;
            public float[] Coefs;
        }

        /// <summary>An instance at the resolution of the (possibly shrunk) crop, before merging tiles.</summary>
        private sealed class ScaledInstance
        {
            public int Class;
            public double Score;
            public bool[] Mask; // ScaledWidth x ScaledHeight
            public int Stride;  // ScaledWidth
            public int Area;
            public int MinX, MinY, MaxX, MaxY;
        }

        public static void Decode(OnnxModel.RunOutput output, ModelManifest manifest, TilePlan plan, InferenceResult result)
        {
            var m = manifest.Model;
            string detName = m.Outputs[0].Name, protoName = m.Outputs[1].Name;
            float[] det = output.Data[detName];
            long[] detShape = output.Shapes[detName];
            float[] proto = output.Data[protoName];
            long[] protoShape = output.Shapes[protoName];
            int classes = manifest.ClassNames.Count;
            int nm = (int)protoShape[1], mh = (int)protoShape[2], mw = (int)protoShape[3];
            if (m.MaskChannels > 0 && nm != m.MaskChannels) throw new InvalidOperationException("Prototype output has " + nm + " channels; manifest says " + m.MaskChannels + ".");
            var d = manifest.Decision;
            int size = plan.TileSize;
            float maskLogit = (float)Math.Log(d.SegMaskThreshold / (1 - d.SegMaskThreshold));

            var scaledInstances = new List<ScaledInstance>();
            result.Tiles = new List<TileOutcome>();
            for (int t = 0; t < plan.Tiles.Count; t++)
            {
                List<Candidate> kept = m.SegFormat == "end2end"
                    ? FromEnd2End(det, detShape, t, classes, nm, d.SegScoreThreshold)
                    : FromRaw(det, detShape, t, classes, nm, (float)d.SegScoreThreshold, (float)d.SegNmsIou);

                var tile = plan.Tiles[t];
                foreach (var c in kept)
                {
                    var inst = MaskForCandidate(c, proto, t, nm, mh, mw, size, maskLogit, tile, plan);
                    if (inst != null) scaledInstances.Add(inst);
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

            var merged = MergeAcrossTiles(scaledInstances);
            result.Instances = merged.Select(s => ToOriginal(s, plan, manifest)).Where(i => i.AreaPixels > 0).OrderByDescending(i => i.Score).ToList();
            Decide(result, manifest);
        }

        /// <summary>The item's prediction from its instances (sorted by score): the best one's class, uncertain below the confidence limit.</summary>
        internal static void Decide(InferenceResult result, ModelManifest manifest)
        {
            var d = manifest.Decision;
            foreach (var i in result.Instances) i.Uncertain = i.Score < d.MinConfidence;
            var top = result.Instances.FirstOrDefault();
            if (top == null)
            {
                result.PredictedClass = null;
                result.PredictedIndex = -1;
                result.NoInstanceFound = true;
                result.Status = InferenceStatus.Uncertain;
                result.UncertainReason = "no instance above score " + d.SegScoreThreshold.ToString("0.00");
                return;
            }
            result.PredictedIndex = top.ClassIndex;
            result.PredictedClass = top.ClassName;
            result.Confidence = top.Score;
            var second = result.Instances.FirstOrDefault(i => i.ClassIndex != top.ClassIndex);
            result.Margin = top.Score - (second?.Score ?? 0);
            result.TopK = result.Instances.GroupBy(i => i.ClassIndex)
                .Select(g => new ClassScore { ClassIndex = g.Key, ClassName = manifest.ClassNames[g.Key], Probability = g.Max(i => i.Score) })
                .OrderByDescending(s => s.Probability).Take(ClassificationDecoder.TopK).ToList();
            bool uncertain = top.Score < d.MinConfidence;
            result.Status = uncertain ? InferenceStatus.Uncertain : InferenceStatus.Ok;
            if (uncertain) result.UncertainReason = "best instance score " + top.Score.ToString("0.000") + " < " + d.MinConfidence.ToString("0.00");
        }

        internal static List<Candidate> FromRaw(float[] det, long[] shape, int t, int classes, int nm, float scoreThr, float iouThr)
        {
            int rows = (int)shape[1], anchors = (int)shape[2];
            if (rows != 4 + classes + nm) throw new InvalidOperationException("Detection output has " + rows + " rows; expected 4 + " + classes + " classes" + (nm > 0 ? " + " + nm + " mask coefficients." : "."));
            int baseT = t * rows * anchors;
            var cands = new List<Candidate>();
            for (int a = 0; a < anchors; a++)
            {
                int bestC = 0;
                float best = det[baseT + 4 * anchors + a];
                for (int c = 1; c < classes; c++)
                {
                    float s = det[baseT + (4 + c) * anchors + a];
                    if (s > best) { best = s; bestC = c; }
                }
                if (!(best > scoreThr)) continue; // Ultralytics keeps score > conf
                float cx = det[baseT + a], cy = det[baseT + anchors + a], w = det[baseT + 2 * anchors + a], h = det[baseT + 3 * anchors + a];
                var coefs = new float[nm];
                for (int k = 0; k < nm; k++) coefs[k] = det[baseT + (4 + classes + k) * anchors + a];
                cands.Add(new Candidate { Tile = t, Class = bestC, Score = best, X1 = cx - w / 2, Y1 = cy - h / 2, X2 = cx + w / 2, Y2 = cy + h / 2, Coefs = coefs });
            }
            cands = cands.OrderByDescending(c => c.Score).Take(MaxCandidates).ToList();
            return Nms(cands, iouThr, MaxDetectionsPerTile);
        }

        internal static List<Candidate> FromEnd2End(float[] det, long[] shape, int t, int classes, int nm, double scoreThr)
        {
            int k = (int)shape[1], cols = (int)shape[2];
            if (cols != 6 + nm) throw new InvalidOperationException("End-to-end output has " + cols + " columns; expected 6 + " + nm + ".");
            var list = new List<Candidate>();
            for (int i = 0; i < k; i++)
            {
                int o = (t * k + i) * cols;
                float score = det[o + 4];
                int cls = (int)det[o + 5];
                if (!(score > scoreThr) || cls < 0 || cls >= classes) continue;
                var coefs = new float[nm];
                Array.Copy(det, o + 6, coefs, 0, nm);
                list.Add(new Candidate { Tile = t, Class = cls, Score = score, X1 = det[o], Y1 = det[o + 1], X2 = det[o + 2], Y2 = det[o + 3], Coefs = coefs });
            }
            return list.OrderByDescending(c => c.Score).Take(MaxDetectionsPerTile).ToList();
        }

        /// <summary>Greedy class-aware NMS on score-sorted candidates (boxes offset per class, as Ultralytics does).</summary>
        public static List<int> NmsIndices(IList<float[]> boxes, IList<int> classes, IList<float> scores, float iouThr, int maxKeep)
        {
            var order = Enumerable.Range(0, boxes.Count).OrderByDescending(i => scores[i]).ToList();
            var keep = new List<int>();
            var suppressed = new bool[boxes.Count];
            foreach (int i in order)
            {
                if (suppressed[i]) continue;
                keep.Add(i);
                if (keep.Count >= maxKeep) break;
                float oi = classes[i] * ClassOffset;
                foreach (int j in order)
                {
                    if (suppressed[j] || j == i) continue;
                    float oj = classes[j] * ClassOffset;
                    if (Iou(boxes[i][0] + oi, boxes[i][1] + oi, boxes[i][2] + oi, boxes[i][3] + oi,
                            boxes[j][0] + oj, boxes[j][1] + oj, boxes[j][2] + oj, boxes[j][3] + oj) > iouThr)
                        suppressed[j] = true;
                }
            }
            return keep;
        }

        private static List<Candidate> Nms(List<Candidate> c, float iouThr, int maxKeep)
        {
            var idx = NmsIndices(c.Select(x => new[] { x.X1, x.Y1, x.X2, x.Y2 }).ToList(), c.Select(x => x.Class).ToList(), c.Select(x => x.Score).ToList(), iouThr, maxKeep);
            return idx.Select(i => c[i]).ToList();
        }

        public static float Iou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2)
        {
            float iw = Math.Min(ax2, bx2) - Math.Max(ax1, bx1);
            float ih = Math.Min(ay2, by2) - Math.Max(ay1, by1);
            if (iw <= 0 || ih <= 0) return 0;
            float inter = iw * ih;
            float union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
            return union <= 0 ? 0 : inter / union;
        }

        private static ScaledInstance MaskForCandidate(Candidate c, float[] proto, int t, int nm, int mh, int mw, int size,
                                                       float maskLogit, TileRect tile, TilePlan plan)
        {
            // Coefficients x prototypes at prototype resolution, zero outside the box scaled to that resolution.
            float rx = (float)mw / size, ry = (float)mh / size;
            float bx1 = c.X1 * rx, by1 = c.Y1 * ry, bx2 = c.X2 * rx, by2 = c.Y2 * ry;
            var low = new float[mh * mw];
            int protoBase = t * nm * mh * mw;
            int plane = mh * mw;
            for (int y = 0; y < mh; y++)
            {
                bool rowIn = y >= by1 && y < by2;
                for (int x = 0; x < mw; x++)
                {
                    if (!rowIn || !(x >= bx1 && x < bx2)) continue;
                    float acc = 0;
                    int p = y * mw + x;
                    for (int k = 0; k < nm; k++) acc += c.Coefs[k] * proto[protoBase + k * plane + p];
                    low[p] = acc;
                }
            }

            // Bilinear upsampling to the tile (PyTorch interpolate, align_corners = false), then threshold,
            // keeping only pixels inside the box and inside the crop.
            int sw = plan.ScaledWidth, sh = plan.ScaledHeight;
            var mask = new bool[sw * sh];
            int area = 0, minX = int.MaxValue, minY = int.MaxValue, maxX = -1, maxY = -1;
            float sx = (float)mw / size, sy = (float)mh / size;
            int u0 = Math.Max(0, (int)Math.Floor(c.X1)), u1 = Math.Min(size - 1, (int)Math.Ceiling(c.X2));
            int v0 = Math.Max(0, (int)Math.Floor(c.Y1)), v1 = Math.Min(size - 1, (int)Math.Ceiling(c.Y2));
            for (int v = v0; v <= v1; v++)
            {
                if (!(v >= c.Y1 && v < c.Y2)) continue;
                int cy = tile.Y + v;
                if (cy < 0 || cy >= sh) continue;
                float srcY = Math.Max(0, sy * (v + 0.5f) - 0.5f);
                int y0 = (int)srcY, y1 = y0 < mh - 1 ? y0 + 1 : y0;
                float ly1 = srcY - y0, ly0 = 1 - ly1;
                for (int u = u0; u <= u1; u++)
                {
                    if (!(u >= c.X1 && u < c.X2)) continue;
                    int cx = tile.X + u;
                    if (cx < 0 || cx >= sw) continue;
                    float srcX = Math.Max(0, sx * (u + 0.5f) - 0.5f);
                    int x0 = (int)srcX, x1 = x0 < mw - 1 ? x0 + 1 : x0;
                    float lx1 = srcX - x0, lx0 = 1 - lx1;
                    float value = ly0 * (lx0 * low[y0 * mw + x0] + lx1 * low[y0 * mw + x1])
                                + ly1 * (lx0 * low[y1 * mw + x0] + lx1 * low[y1 * mw + x1]);
                    if (!(value > maskLogit)) continue;
                    int idx = cy * sw + cx;
                    if (!mask[idx]) { mask[idx] = true; area++; }
                    if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
                    if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
                }
            }
            if (area == 0) return null;
            return new ScaledInstance { Class = c.Class, Score = c.Score, Mask = mask, Stride = sw, Area = area, MinX = minX, MinY = minY, MaxX = maxX, MaxY = maxY };
        }

        /// <summary>
        /// Overlapping tiles see the same defect more than once. Same-class instances whose masks
        /// overlap by more than 30 % of the smaller one, or touch along the tile overlap, are united.
        /// </summary>
        private static List<ScaledInstance> MergeAcrossTiles(List<ScaledInstance> list)
        {
            var sorted = list.OrderByDescending(i => i.Score).ToList();
            var result = new List<ScaledInstance>();
            foreach (var inst in sorted)
            {
                ScaledInstance target = null;
                foreach (var r in result)
                {
                    if (r.Class != inst.Class) continue;
                    if (inst.MaxX < r.MinX - 1 || inst.MinX > r.MaxX + 1 || inst.MaxY < r.MinY - 1 || inst.MinY > r.MaxY + 1) continue;
                    int inter = 0;
                    int x0 = Math.Max(inst.MinX, r.MinX), x1 = Math.Min(inst.MaxX, r.MaxX);
                    int y0 = Math.Max(inst.MinY, r.MinY), y1 = Math.Min(inst.MaxY, r.MaxY);
                    for (int y = y0; y <= y1; y++)
                        for (int x = x0; x <= x1; x++)
                        {
                            int i = y * inst.Stride + x;
                            if (inst.Mask[i] && r.Mask[i]) inter++;
                        }
                    if (inter > 0.3 * Math.Min(inst.Area, r.Area)) { target = r; break; }
                }
                if (target == null) { result.Add(inst); continue; }
                int stride = inst.Stride;
                for (int y = inst.MinY; y <= inst.MaxY; y++)
                    for (int x = inst.MinX; x <= inst.MaxX; x++)
                    {
                        int i = y * stride + x;
                        if (inst.Mask[i] && !target.Mask[i]) { target.Mask[i] = true; target.Area++; }
                    }
                target.MinX = Math.Min(target.MinX, inst.MinX); target.MaxX = Math.Max(target.MaxX, inst.MaxX);
                target.MinY = Math.Min(target.MinY, inst.MinY); target.MaxY = Math.Max(target.MaxY, inst.MaxY);
                target.Score = Math.Max(target.Score, inst.Score);
            }
            return result;
        }

        private static SegInstance ToOriginal(ScaledInstance s, TilePlan plan, ModelManifest manifest)
        {
            int w = plan.SourceWidth, h = plan.SourceHeight, sw = plan.ScaledWidth, sh = plan.ScaledHeight;
            bool[] mask;
            int area = 0, minX = int.MaxValue, minY = int.MaxValue, maxX = -1, maxY = -1;
            if (!plan.Downscaled)
            {
                mask = s.Mask;
                area = s.Area; minX = s.MinX; minY = s.MinY; maxX = s.MaxX; maxY = s.MaxY;
            }
            else
            {
                // Each original pixel takes the value of the shrunk pixel whose area it falls in.
                mask = new bool[w * h];
                var mapX = new int[w];
                for (int x = 0; x < w; x++) mapX[x] = Math.Min(sw - 1, (int)((long)x * sw / w));
                for (int y = 0; y < h; y++)
                {
                    int syy = Math.Min(sh - 1, (int)((long)y * sh / h));
                    if (syy < s.MinY || syy > s.MaxY) continue;
                    for (int x = 0; x < w; x++)
                    {
                        if (!s.Mask[syy * sw + mapX[x]]) continue;
                        mask[y * w + x] = true; area++;
                        if (x < minX) minX = x; if (x > maxX) maxX = x;
                        if (y < minY) minY = y; if (y > maxY) maxY = y;
                    }
                }
            }
            return new SegInstance
            {
                ClassIndex = s.Class,
                ClassName = manifest.ClassNames[s.Class],
                Score = s.Score,
                Mask = mask,
                AreaPixels = area,
                X0 = area > 0 ? minX : 0,
                Y0 = area > 0 ? minY : 0,
                X1 = area > 0 ? maxX + 1 : 0,
                Y1 = area > 0 ? maxY + 1 : 0,
            };
        }
    }
}
