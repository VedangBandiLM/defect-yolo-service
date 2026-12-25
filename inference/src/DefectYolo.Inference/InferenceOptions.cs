namespace DefectYolo.Inference;

/// <summary>The "Inference" section of appsettings.json; each value can also come from the command line.</summary>
public sealed class InferenceOptions
{
    public const string Section = "Inference";

    /// <summary>Address to listen on. Keep 127.0.0.1: the service has no authentication.</summary>
    public string Bind { get; set; } = "127.0.0.1";

    public int Port { get; set; } = 5181;

    /// <summary>Holds registry\ (the model versions) and tmp\. Empty means %ProgramData%\defect-yolo-service\inference.</summary>
    public string DataRoot { get; set; } = "";

    /// <summary>ONNX Runtime intra-op threads per session; 0 means one per physical core.</summary>
    public int IntraOpThreads { get; set; } = 2;

    /// <summary>Predictions that run at the same time; further requests wait for a free slot.</summary>
    public int MaxConcurrentPredictions { get; set; } = 4;

    /// <summary>Largest package zip accepted by import, in bytes.</summary>
    public long MaxPackageBytes { get; set; } = 1L << 30;

    /// <summary>Largest total size of the files unpacked from one package, in bytes.</summary>
    public long MaxExtractedBytes { get; set; } = 4L << 30;

    public int MaxPackageEntries { get; set; } = 100_000;

    /// <summary>Largest predict body, in bytes.</summary>
    public long MaxImageBytes { get; set; } = 64L << 20;

    /// <summary>Largest image accepted, in pixels (width times height).</summary>
    public long MaxImagePixels { get; set; } = 64_000_000;

    /// <summary>Versions that are not active but stay loaded after an import or a ?version=N prediction.</summary>
    public int MaxCachedTestVersions { get; set; } = 2;

    /// <summary>Accept { "path": "..." } import bodies that name a zip file on this computer.</summary>
    public bool AllowPathImport { get; set; } = true;

    public string ResolvedDataRoot() => string.IsNullOrWhiteSpace(DataRoot)
        ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData), "defect-yolo-service", "inference")
        : Path.GetFullPath(DataRoot);
}
