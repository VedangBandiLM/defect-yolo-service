using DefectYolo.Engine;

namespace DefectYolo.Inference.Registry;

/// <summary>
/// One loaded model version: its engine (and ONNX Runtime session), shared by every prediction that uses it.
/// Reference counted: the registry holds one reference while the version is active or cached, and each running
/// prediction holds one. <see cref="Retire"/> drops the registry's reference; the engine is disposed when the last
/// running prediction releases its own, so a replaced version finishes its work first.
/// </summary>
public sealed class VersionHandle
{
    private readonly DefectInferenceEngine _engine;
    private int _references = 1;
    private int _retired;

    public string Model { get; }
    public int Version { get; }
    public string Directory { get; }
    public DefectInferenceEngine Engine => _engine;
    public ModelManifest Manifest => _engine.Manifest;
    public bool IsDisposed => Volatile.Read(ref _references) <= 0;
    public bool IsRetired => Volatile.Read(ref _retired) != 0;
    /// <summary>Running predictions plus the registry's reference.</summary>
    public int References => Math.Max(0, Volatile.Read(ref _references));
    /// <summary>Stopwatch timestamp of the last use, for the cache of inactive versions.</summary>
    public long LastUsed => Interlocked.Read(ref _lastUsed);
    private long _lastUsed = System.Diagnostics.Stopwatch.GetTimestamp();

    public void Touch() => Interlocked.Exchange(ref _lastUsed, System.Diagnostics.Stopwatch.GetTimestamp());

    public VersionHandle(string model, int version, string directory, DefectInferenceEngine engine)
    {
        Model = model;
        Version = version;
        Directory = directory;
        _engine = engine ?? throw new ArgumentNullException(nameof(engine));
    }

    /// <summary>Takes a reference for one prediction; false when the version has already been disposed.</summary>
    public bool TryAcquire()
    {
        while (true)
        {
            int current = Volatile.Read(ref _references);
            if (current <= 0) return false;
            if (Interlocked.CompareExchange(ref _references, current + 1, current) == current) return true;
        }
    }

    /// <summary>Gives back a reference taken with <see cref="TryAcquire"/>.</summary>
    public void Release()
    {
        int left = Interlocked.Decrement(ref _references);
        if (left == 0) _engine.Dispose();
        else if (left < 0) throw new InvalidOperationException("A version handle was released more often than acquired.");
    }

    /// <summary>The registry no longer hands this version out. Safe to call more than once.</summary>
    public void Retire()
    {
        if (Interlocked.Exchange(ref _retired, 1) == 0) Release();
    }
}
