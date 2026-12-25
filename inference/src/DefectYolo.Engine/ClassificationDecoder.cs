using System;
using System.Collections.Generic;
using System.Linq;

namespace DefectYolo.Engine
{
    /// <summary>
    /// Turns a classification output [tiles, classes] into one decision for the crop.
    /// Ultralytics classification exports already end in Softmax (verified on yolo26n-cls and
    /// yolo11n-cls exports with ultralytics 8.4.251: every row sums to 1); the manifest says so in
    /// OutputIsProbability, otherwise a softmax is applied here.
    /// </summary>
    public static class ClassificationDecoder
    {
        public const int TopK = 5;

        /// <summary>Per-tile probabilities, [tiles][classes], in double.</summary>
        public static double[][] TileProbabilities(float[] output, int tiles, int classes, bool isProbability)
        {
            if (output.Length != tiles * classes)
                throw new InvalidOperationException("Classification output has " + output.Length + " values; expected " + tiles + " x " + classes + ".");
            var result = new double[tiles][];
            for (int t = 0; t < tiles; t++)
            {
                var row = new double[classes];
                for (int c = 0; c < classes; c++) row[c] = output[t * classes + c];
                if (!isProbability) Softmax(row);
                foreach (var v in row)
                    if (double.IsNaN(v) || double.IsInfinity(v)) throw new InvalidOperationException("The model returned NaN or infinity.");
                result[t] = row;
            }
            return result;
        }

        public static void Softmax(double[] row)
        {
            double max = row.Max();
            double sum = 0;
            for (int i = 0; i < row.Length; i++) { row[i] = Math.Exp(row[i] - max); sum += row[i]; }
            for (int i = 0; i < row.Length; i++) row[i] /= sum;
        }

        /// <summary>
        /// "mean": average of the tile probabilities. "max": per class the highest tile probability,
        /// renormalised to sum to 1 (so a defect seen clearly in one tile of a long crop is not diluted
        /// by background tiles).
        /// </summary>
        public static double[] Aggregate(double[][] tileProbs, string aggregation)
        {
            int classes = tileProbs[0].Length;
            var agg = new double[classes];
            if (aggregation == "max")
            {
                for (int c = 0; c < classes; c++) agg[c] = tileProbs.Max(p => p[c]);
                double sum = agg.Sum();
                if (sum > 0) for (int c = 0; c < classes; c++) agg[c] /= sum;
            }
            else
            {
                foreach (var p in tileProbs) for (int c = 0; c < classes; c++) agg[c] += p[c];
                for (int c = 0; c < classes; c++) agg[c] /= tileProbs.Length;
            }
            return agg;
        }

        public static void Decode(float[] output, ModelManifest manifest, TilePlan plan, InferenceResult result)
        {
            int classes = manifest.ClassNames.Count;
            int tiles = plan.Tiles.Count;
            var tileProbs = TileProbabilities(output, tiles, classes, manifest.Model.OutputIsProbability);
            var probs = Aggregate(tileProbs, manifest.Preprocess.TileAggregation);

            var order = Enumerable.Range(0, classes).OrderByDescending(c => probs[c]).ThenBy(c => c).ToArray();
            int top = order[0];
            result.PredictedIndex = top;
            result.PredictedClass = manifest.ClassNames[top];
            result.Confidence = probs[top];
            result.Margin = classes > 1 ? probs[top] - probs[order[1]] : probs[top];
            result.TopK = order.Take(Math.Min(TopK, classes))
                .Select(c => new ClassScore { ClassIndex = c, ClassName = manifest.ClassNames[c], Probability = probs[c] }).ToList();
            result.Probabilities = probs;

            result.Tiles = new List<TileOutcome>(tiles);
            for (int t = 0; t < tiles; t++)
            {
                int best = 0;
                for (int c = 1; c < classes; c++) if (tileProbs[t][c] > tileProbs[t][best]) best = c;
                result.Tiles.Add(new TileOutcome { Tile = plan.Tiles[t], TopClass = best, TopClassName = manifest.ClassNames[best], TopProbability = tileProbs[t][best] });
            }

            var d = manifest.Decision;
            bool uncertain = result.Confidence < d.MinConfidence || (classes > 1 && result.Margin < d.MinMargin);
            result.Status = uncertain ? InferenceStatus.Uncertain : InferenceStatus.Ok;
            if (uncertain)
                result.UncertainReason = result.Confidence < d.MinConfidence
                    ? "confidence " + result.Confidence.ToString("0.000") + " < " + d.MinConfidence.ToString("0.00")
                    : "margin " + result.Margin.ToString("0.000") + " < " + d.MinMargin.ToString("0.00");
        }
    }
}
