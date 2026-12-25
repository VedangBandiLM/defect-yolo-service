using DefectYolo.Engine;
using DefectYolo.Inference.Registry;

namespace DefectYolo.Inference.Api;

/// <summary>
/// The predict answer, field for field and in the order of docs/CONTRACT.md section 4. The first three fields have
/// the shape of a common classifier server's answer, so an existing client can read them unchanged.
/// </summary>
public sealed class PredictResponse
{
    /// <summary>Index of <see cref="PredictedLabel"/> in <see cref="Classes"/>; -1 when nothing was found.</summary>
    public int Label { get; set; }
    public string PredictedLabel { get; set; }
    /// <summary>Classify: class probabilities. Segment and detect: each class's best region score, 0 when none.</summary>
    public double[] Score { get; set; }
    /// <summary>ok, uncertain or nothing_found (an error has its own answer).</summary>
    public string Status { get; set; }
    public double Confidence { get; set; }
    public double Margin { get; set; }
    public List<string> Classes { get; set; }
    public string Model { get; set; }
    public int Version { get; set; }
    public string Task { get; set; }
    public List<RegionDto> Regions { get; set; }
    public int Tiles { get; set; }
    public PredictTimings TimingsMs { get; set; }

    /// <summary>The answer for a successful inference; null when the engine reported an error.</summary>
    public static PredictResponse From(PredictOutcome outcome, double decodeMs, double totalMs)
    {
        var r = outcome.Result;
        var m = outcome.Manifest;
        if (r.Status == InferenceStatus.Error || r.Status == InferenceStatus.Skipped) return null;
        bool regions = ModelManifest.FindsRegions(m.Task);
        double[] score;
        if (regions)
        {
            score = new double[m.ClassNames.Count];
            foreach (var i in r.Instances)
                if (i.ClassIndex >= 0 && i.ClassIndex < score.Length) score[i.ClassIndex] = Math.Max(score[i.ClassIndex], i.Score);
        }
        else score = (double[])r.Probabilities.Clone();

        bool found = r.PredictedClass != null;
        return new PredictResponse
        {
            Label = found ? r.PredictedIndex : -1,
            PredictedLabel = found ? r.PredictedClass : "",
            Score = score,
            Status = PackageCheck.StatusOf(r, m),
            Confidence = found ? r.Confidence : 0,
            Margin = found ? r.Margin : 0,
            Classes = m.ClassNames,
            Model = outcome.Model,
            Version = outcome.Version,
            Task = m.Task,
            Regions = PackageCheck.RegionsOf(r),
            Tiles = r.Plan?.Tiles.Count ?? 0,
            TimingsMs = new PredictTimings
            {
                Preprocess = Round(r.Timings.PreprocessMs),
                Run = Round(r.Timings.ModelRunMs),
                Postprocess = Round(r.Timings.PostprocessMs),
                Total = Round(totalMs),
                Decode = Round(decodeMs),
            },
        };
    }

    private static double Round(double ms) => Math.Round(ms, 3);
}

public sealed class PredictTimings
{
    public double Preprocess { get; set; }
    public double Run { get; set; }
    public double Postprocess { get; set; }
    /// <summary>From the received body to the finished answer: decoding, waiting for a free slot, and the three stages.</summary>
    public double Total { get; set; }
    /// <summary>Decoding the image bytes.</summary>
    public double Decode { get; set; }
}

/// <summary>A failed prediction: never carries a class or scores, so no earlier answer can be mistaken for it.</summary>
public sealed class PredictError
{
    public string Status { get; set; } = "error";
    public string Error { get; set; }
    public string Code { get; set; }
}
