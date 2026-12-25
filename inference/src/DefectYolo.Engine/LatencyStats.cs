using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace DefectYolo.Engine
{
    /// <summary>Summary of a list of durations in ms. Percentiles use the nearest-rank method on the sorted values.</summary>
    public sealed class LatencyStats
    {
        public int Count { get; set; }
        public double Min { get; set; }
        public double Max { get; set; }
        public double Mean { get; set; }
        public double Median { get; set; }
        public double P95 { get; set; }
        public double P99 { get; set; }

        public static LatencyStats From(IEnumerable<double> values)
        {
            var v = values.Where(x => !double.IsNaN(x)).OrderBy(x => x).ToArray();
            if (v.Length == 0) return new LatencyStats();
            return new LatencyStats
            {
                Count = v.Length,
                Min = v[0],
                Max = v[v.Length - 1],
                Mean = v.Average(),
                Median = Percentile(v, 50),
                P95 = Percentile(v, 95),
                P99 = Percentile(v, 99),
            };
        }

        /// <summary>Nearest rank: the smallest value with at least p % of the values at or below it.</summary>
        public static double Percentile(double[] sorted, double p)
        {
            if (sorted.Length == 0) return double.NaN;
            int rank = (int)Math.Ceiling(p / 100.0 * sorted.Length);
            rank = Math.Max(1, Math.Min(sorted.Length, rank));
            return sorted[rank - 1];
        }

        /// <summary>p99 of fewer than 100 values is just the maximum; say so instead of implying precision.</summary>
        public string Caveat => Count == 0 ? "no samples" : Count < 20 ? "too few samples for percentiles" : Count < 100 ? "p99 = max (fewer than 100 samples)" : null;

        public override string ToString() => Count == 0 ? "n=0" : string.Format(CultureInfo.InvariantCulture,
            "n={0} median {1:0.00} p95 {2:0.00} p99 {3:0.00} min {4:0.00} max {5:0.00} mean {6:0.00} ms",
            Count, Median, P95, P99, Min, Max, Mean);
    }
}
