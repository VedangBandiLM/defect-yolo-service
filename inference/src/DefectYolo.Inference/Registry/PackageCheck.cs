using System.Diagnostics;
using System.Globalization;
using DefectYolo.Engine;
using DefectYolo.Inference.Imaging;

namespace DefectYolo.Inference.Registry;

/// <summary>
/// Re-runs a package's check.json items through the engine and compares the answers with the contract's tolerances
/// (docs/CONTRACT.md section 4):
/// <list type="bullet">
/// <item>classify: the same predicted class, and confidence within 0.001;</item>
/// <item>segment and detect: the same number of regions, the same classes, box corners within 1 pixel and scores
/// within 0.001 (the regions' scores, the item's confidence and its per-class scores).</item>
/// </list>
/// </summary>
public static class PackageCheck
{
    public const double ConfidenceTolerance = 0.001;
    public const double ScoreTolerance = 0.001;
    public const double BoxTolerancePixels = 1.0;
    /// <summary>Absorbs the rounding of a decimal written to JSON; far below any tolerance.</summary>
    private const double Epsilon = 1e-9;

    public static void RunItems(CheckResult result, string versionDir, CheckFile check, DefectInferenceEngine engine, long maxPixels)
    {
        var manifest = engine.Manifest;
        result.Items = check.Items.Count;
        result.Verifiable = true;
        foreach (var item in check.Items)
        {
            string reason;
            InferenceResult actual = null;
            try
            {
                string path = ResolveItemPath(versionDir, item?.File);
                var image = ImageDecoder.Decode(File.ReadAllBytes(path), maxPixels);
                actual = engine.Infer(image, item.Id);
                reason = ModelManifest.FindsRegions(manifest.Task)
                    ? CompareRegions(item, actual, manifest.ClassNames, result.Worst)
                    : CompareClassify(item, actual, result.Worst);
            }
            catch (Exception ex) when (ex is InvalidDataException or IOException or UnauthorizedAccessException or ArgumentException)
            {
                reason = "the image could not be read: " + ex.Message;
            }

            if (reason == null) { result.Agree++; continue; }
            result.Failures.Add(new CheckFailure
            {
                Id = item?.Id,
                File = item?.File,
                Reason = reason,
                Expected = item == null ? null : new CheckAnswer
                {
                    Status = item.Status,
                    Predicted = item.Predicted,
                    Confidence = item.Confidence,
                    Regions = item.Regions ?? new List<RegionDto>(),
                },
                Actual = actual == null ? null : new CheckAnswer
                {
                    Status = StatusOf(actual, manifest),
                    Predicted = actual.PredictedClass ?? (actual.Status == InferenceStatus.Error ? null : ""),
                    Confidence = actual.Status == InferenceStatus.Error ? null : actual.Confidence,
                    Regions = RegionsOf(actual),
                    Error = actual.Error,
                },
            });
        }
    }

    /// <summary>The item's file inside the version folder; refuses absolute paths and anything that leaves the folder.</summary>
    public static string ResolveItemPath(string versionDir, string file)
    {
        if (string.IsNullOrWhiteSpace(file)) throw new InvalidDataException("the check item names no file");
        string n = file.Replace('\\', '/');
        if (n.StartsWith('/') || n.Contains(':') || n.Contains("..", StringComparison.Ordinal) || Path.IsPathRooted(n))
            throw new InvalidDataException("the check item's file '" + file + "' is not a relative path inside the package");
        string root = Path.GetFullPath(versionDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        string full = Path.GetFullPath(Path.Combine(root, n.Replace('/', Path.DirectorySeparatorChar)));
        if (!full.StartsWith(root, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("the check item's file '" + file + "' points outside the package");
        if (!File.Exists(full)) throw new FileNotFoundException("the package has no file '" + file + "'");
        return full;
    }

    private static string CompareClassify(CheckItem expected, InferenceResult actual, CheckWorst worst)
    {
        bool expectedError = string.Equals(expected.Status, "error", StringComparison.OrdinalIgnoreCase);
        if (actual.Status == InferenceStatus.Error) return expectedError ? null : "the engine failed: " + actual.Error;
        if (expectedError) return "check.json records an error for this item, but the engine gave an answer";
        if (!string.Equals(expected.Predicted, actual.PredictedClass, StringComparison.Ordinal))
            return "predicted " + Quote(actual.PredictedClass) + ", check.json says " + Quote(expected.Predicted);
        if (expected.Confidence == null) return "check.json gives no confidence";

        if (expected.Scores != null && actual.Probabilities != null && expected.Scores.Count == actual.Probabilities.Length)
            for (int i = 0; i < actual.Probabilities.Length; i++)
                worst.Score = Math.Max(worst.Score, Math.Abs(expected.Scores[i] - actual.Probabilities[i]));

        double d = Math.Abs(expected.Confidence.Value - actual.Confidence);
        worst.Confidence = Math.Max(worst.Confidence, d);
        if (d > ConfidenceTolerance + Epsilon)
            return "confidence " + F(actual.Confidence) + ", check.json says " + F(expected.Confidence.Value) + ": a difference of " + F(d) + ", more than " + F(ConfidenceTolerance);
        return null;
    }

    private static string CompareRegions(CheckItem expected, InferenceResult actual, IList<string> classNames, CheckWorst worst)
    {
        bool expectedError = string.Equals(expected.Status, "error", StringComparison.OrdinalIgnoreCase);
        if (actual.Status == InferenceStatus.Error) return expectedError ? null : "the engine failed: " + actual.Error;
        if (expectedError) return "check.json records an error for this item, but the engine gave an answer";

        var want = expected.Regions ?? new List<RegionDto>();
        var got = RegionsOf(actual);
        if (want.Count != got.Count) return got.Count + " region(s) found, check.json has " + want.Count;
        foreach (var r in want)
            if (r?.Box == null || r.Box.Length != 4) return "check.json has a region without a box [x0, y0, x1, y1]";

        var wantClasses = want.Select(r => r.Class ?? "").OrderBy(c => c, StringComparer.Ordinal).ToList();
        var gotClasses = got.Select(r => r.Class ?? "").OrderBy(c => c, StringComparer.Ordinal).ToList();
        if (!wantClasses.SequenceEqual(gotClasses, StringComparer.Ordinal))
            return "classes found [" + string.Join(", ", gotClasses) + "], check.json has [" + string.Join(", ", wantClasses) + "]";

        string reason = null;
        var used = new bool[got.Count];
        foreach (var w in want)
        {
            int best = -1;
            double bestCorner = double.MaxValue;
            for (int j = 0; j < got.Count; j++)
            {
                if (used[j] || !string.Equals(got[j].Class, w.Class, StringComparison.Ordinal)) continue;
                double c = MaxCornerDifference(w.Box, got[j].Box);
                if (c < bestCorner) { bestCorner = c; best = j; }
            }
            used[best] = true;
            double ds = Math.Abs(w.Score - got[best].Score);
            worst.BoxCorner = Math.Max(worst.BoxCorner, bestCorner);
            worst.RegionScore = Math.Max(worst.RegionScore, ds);
            if (reason == null && bestCorner > BoxTolerancePixels + Epsilon)
                reason = "a " + w.Class + " box differs by " + F(bestCorner) + " px, more than " + F(BoxTolerancePixels);
            if (reason == null && ds > ScoreTolerance + Epsilon)
                reason = "a " + w.Class + " score is " + F(got[best].Score) + ", check.json says " + F(w.Score) + ": more than " + F(ScoreTolerance) + " apart";
        }

        // The item's confidence (the best region's score, 0 when nothing was found) and its scores (each class's best
        // region score) are compared too, with the same tolerance, so check.json must agree with itself.
        if (expected.Confidence != null)
        {
            double actualConfidence = got.Count == 0 ? 0 : actual.Confidence;
            double dc = Math.Abs(expected.Confidence.Value - actualConfidence);
            worst.Confidence = Math.Max(worst.Confidence, dc);
            if (reason == null && dc > ConfidenceTolerance + Epsilon)
                reason = "confidence " + F(actualConfidence) + ", check.json says " + F(expected.Confidence.Value) + ": a difference of " + F(dc) + ", more than " + F(ConfidenceTolerance);
        }
        if (expected.Scores != null && expected.Scores.Count > 0)
        {
            int classCount = classNames.Count;
            var best = BestScorePerClass(actual, classCount);
            if (expected.Scores.Count != classCount)
                return reason ?? "check.json gives " + expected.Scores.Count + " scores for " + classCount + " classes";
            for (int i = 0; i < classCount; i++)
            {
                double d = Math.Abs(expected.Scores[i] - best[i]);
                worst.Score = Math.Max(worst.Score, d);
                if (reason == null && d > ScoreTolerance + Epsilon)
                    reason = "the best " + Quote(classNames[i]) + " score is " + F(best[i]) + ", check.json says " + F(expected.Scores[i]) + ": more than " + F(ScoreTolerance) + " apart";
            }
        }
        return reason;
    }

    /// <summary>Each class's best region score, 0 for a class with no region.</summary>
    private static double[] BestScorePerClass(InferenceResult r, int classCount)
    {
        var best = new double[classCount];
        foreach (var i in r.Instances ?? new List<SegInstance>())
            if (i.ClassIndex >= 0 && i.ClassIndex < classCount) best[i.ClassIndex] = Math.Max(best[i.ClassIndex], i.Score);
        return best;
    }

    private static double MaxCornerDifference(double[] a, double[] b)
    {
        double m = 0;
        for (int i = 0; i < 4; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    /// <summary>
    /// The answer's status as the contract defines it: nothing_found when a segment or detect model found no region,
    /// otherwise the engine's own decision: for classify, uncertain when the confidence is below decision.minConfidence
    /// or the margin below minMargin; for segment and detect, uncertain when the best region's score is below
    /// minConfidence. The margin does not count for regions: two different defects in one image are not a doubt.
    /// </summary>
    public static string StatusOf(InferenceResult r, ModelManifest m)
    {
        if (r.Status == InferenceStatus.Error || r.Status == InferenceStatus.Skipped) return "error";
        bool regions = ModelManifest.FindsRegions(m.Task);
        if (regions && (r.NoInstanceFound || r.Instances.Count == 0)) return "nothing_found";
        return r.Status == InferenceStatus.Uncertain ? "uncertain" : "ok";
    }

    /// <summary>The regions of a segment or detect answer, best first; empty for classify.</summary>
    public static List<RegionDto> RegionsOf(InferenceResult r) =>
        (r.Instances ?? new List<SegInstance>())
            .Select(i => new RegionDto { Class = i.ClassName, Score = i.Score, Box = new double[] { i.X0, i.Y0, i.X1, i.Y1 } })
            .ToList();

    private static string Quote(string s) => s == null ? "nothing" : "'" + s + "'";

    private static string F(double v) => v.ToString("0.######", CultureInfo.InvariantCulture);

    public static double Seconds(Stopwatch sw) => Math.Round(sw.Elapsed.TotalSeconds, 3);
}
