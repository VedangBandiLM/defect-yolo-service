using System.Text.Json.Nodes;

namespace DefectYolo.Inference.Registry;

/// <summary>A region as check.json and the predict answer write it: class, score, box [x0, y0, x1, y1] in image pixels.</summary>
public sealed class RegionDto
{
    public string Class { get; set; }
    public double Score { get; set; }
    public double[] Box { get; set; }
}

/// <summary>check.json in a package (format "dys-check-1").</summary>
public sealed class CheckFile
{
    public const string CurrentFormat = "dys-check-1";

    public string Format { get; set; }
    public string OnnxSha256 { get; set; }
    public List<CheckItem> Items { get; set; }
}

public sealed class CheckItem
{
    public string Id { get; set; }
    public string File { get; set; }
    public string Status { get; set; }
    public string Predicted { get; set; }
    public double? Confidence { get; set; }
    public List<double> Scores { get; set; }
    public List<RegionDto> Regions { get; set; }
}

/// <summary>An answer in a check failure: what check.json says, or what the engine gave.</summary>
public sealed class CheckAnswer
{
    public string Status { get; set; }
    public string Predicted { get; set; }
    public double? Confidence { get; set; }
    public List<RegionDto> Regions { get; set; }
    public string Error { get; set; }
}

public sealed class CheckFailure
{
    public string Id { get; set; }
    public string File { get; set; }
    public string Reason { get; set; }
    public CheckAnswer Expected { get; set; }
    public CheckAnswer Actual { get; set; }
}

/// <summary>The largest differences seen between the package's answers and the engine's, over the items compared.</summary>
public sealed class CheckWorst
{
    /// <summary>Classify: |confidence difference| on items with the same class.</summary>
    public double Confidence { get; set; }
    /// <summary>Classify: largest |difference| over the class probabilities.</summary>
    public double Score { get; set; }
    /// <summary>Segment and detect: |score difference| of matched regions.</summary>
    public double RegionScore { get; set; }
    /// <summary>Segment and detect: largest box corner difference of matched regions, in pixels.</summary>
    public double BoxCorner { get; set; }
}

public sealed class CheckResult
{
    public int Items { get; set; }
    public int Agree { get; set; }
    public List<CheckFailure> Failures { get; set; } = new();
    public CheckWorst Worst { get; set; } = new();
    /// <summary>False when there was nothing to compare: no check.json, no items, or a model that does not load.</summary>
    public bool Verifiable { get; set; }
    /// <summary>Problems with the package as a whole (checksum, loading, check.json), as opposed to single items.</summary>
    public List<string> Problems { get; set; } = new();
    public double Seconds { get; set; }
}

/// <summary>The import answer; also stored as import.json in the version folder.</summary>
public sealed class ImportRecord
{
    public string Model { get; set; }
    public int Version { get; set; }
    public string Task { get; set; }
    public List<string> ClassNames { get; set; }
    public bool Verified { get; set; }
    public CheckResult Check { get; set; }
    /// <summary>Why the version is not verified, in one sentence; null when it is.</summary>
    public string Reason { get; set; }
    public string ImportedUtc { get; set; }
    public string ModelSha256 { get; set; }
    public long ModelSizeBytes { get; set; }
    public string PackageSha256 { get; set; }
}

public sealed class ActivationEntry
{
    /// <summary>The version made active; null for a deactivation.</summary>
    public int? Version { get; set; }
    public string ActivatedUtc { get; set; }
    public string By { get; set; }
    /// <summary>"activate" or "deactivate".</summary>
    public string Action { get; set; }
}

/// <summary>&lt;model&gt;\active.json: the active version and the history of changes, oldest first.</summary>
public sealed class ActiveRecord
{
    public int? Version { get; set; }
    public string ActivatedUtc { get; set; }
    public string By { get; set; }
    public List<ActivationEntry> History { get; set; } = new();
}

/// <summary>&lt;model&gt;\model.json: the model's name as first written, and the last version number handed out.</summary>
public sealed class ModelRecord
{
    public string Model { get; set; }
    public string CreatedUtc { get; set; }
    public int LastVersion { get; set; }
}

public sealed class ModelSummary
{
    public string Model { get; set; }
    public int? Active { get; set; }
    public int Versions { get; set; }
}

public sealed class ActiveInfo
{
    public int Version { get; set; }
    public string ActivatedUtc { get; set; }
    public string By { get; set; }
}

public sealed class VersionInfo
{
    public int Version { get; set; }
    public bool Active { get; set; }
    public string ImportedUtc { get; set; }
    public string Task { get; set; }
    public List<string> ClassNames { get; set; }
    public bool Verified { get; set; }
    public string Reason { get; set; }
    public CheckResult Check { get; set; }
    public JsonObject Report { get; set; }
    public JsonObject Package { get; set; }
    public string ModelSha256 { get; set; }
    public long ModelSizeBytes { get; set; }
}

public sealed class ModelDetail
{
    public string Model { get; set; }
    public ActiveInfo Active { get; set; }
    /// <summary>Why the active version could not be loaded, if it could not.</summary>
    public string ActiveError { get; set; }
    public List<VersionInfo> Versions { get; set; }
    public List<ActivationEntry> History { get; set; }
}

public sealed class ActivationResult
{
    public string Model { get; set; }
    public ActiveInfo Active { get; set; }
    public int? Previous { get; set; }
}
