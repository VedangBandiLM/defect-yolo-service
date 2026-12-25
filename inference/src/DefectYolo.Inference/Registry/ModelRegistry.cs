using System.Collections.Concurrent;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using DefectYolo.Engine;
using DefectYolo.Inference.Api;
using Microsoft.Extensions.Options;

namespace DefectYolo.Inference.Registry;

/// <summary>What one prediction produced, with the version that produced it.</summary>
public sealed record PredictOutcome(string Model, int Version, ModelManifest Manifest, InferenceResult Result);

/// <summary>
/// The model registry on disk and in memory.
/// <code>
/// &lt;dataRoot&gt;\registry\&lt;model&gt;\model.json          name and the last version number handed out
/// &lt;dataRoot&gt;\registry\&lt;model&gt;\active.json         the active version and its history
/// &lt;dataRoot&gt;\registry\&lt;model&gt;\&lt;version&gt;\         the package unzipped, plus import.json (the check result)
/// &lt;dataRoot&gt;\tmp\                                uploads and packages being unpacked
/// </code>
/// Management calls (import, activate, deactivate, delete) take a per-model lock. Predictions do not: they take a
/// reference on the active version's handle, so activation can swap it at any time and the replaced version is
/// disposed after its last running prediction.
/// </summary>
public sealed class ModelRegistry : IDisposable
{
    public const string ModelFile = "model.json";
    public const string ActiveFile = "active.json";
    public const string ImportFile = "import.json";
    public const string ManifestFile = "manifest.json";
    public const string CheckFileName = "check.json";
    public const string ReportFile = "report.json";

    private static readonly TimeSpan LoadRetryDelay = TimeSpan.FromSeconds(10);

    private readonly InferenceOptions _options;
    private readonly ILogger<ModelRegistry> _log;
    private readonly ConcurrentDictionary<string, ModelState> _models = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _createLock = new();
    private readonly SemaphoreSlim _predictionSlots;
    private int _disposed;

    public string DataRoot { get; }
    public string RegistryDir { get; }
    public string TempDir { get; }
    public InferenceOptions Options => _options;
    public int ModelCount => _models.Count;

    /// <summary>In-memory state of one model.</summary>
    private sealed class ModelState
    {
        public ModelState(string name, string dir) { Name = name; Dir = dir; }
        public string Name { get; }
        public string Dir { get; }
        public SemaphoreSlim Lock { get; } = new(1, 1);
        /// <summary>The loaded active version; read without the lock, replaced with Interlocked.Exchange.</summary>
        public VersionHandle Active;
        /// <summary>The active version from active.json, 0 for none.</summary>
        public volatile int ActiveVersion;
        public volatile string ActiveError;
        public DateTime ActiveErrorUtc;
        /// <summary>Loaded versions that are not active: after an import, or for ?version=N predictions.</summary>
        public ConcurrentDictionary<int, VersionHandle> Cached { get; } = new();
    }

    public ModelRegistry(IOptions<InferenceOptions> options, ILogger<ModelRegistry> log)
    {
        _options = options.Value;
        _log = log;
        DataRoot = _options.ResolvedDataRoot();
        RegistryDir = Path.Combine(DataRoot, "registry");
        TempDir = Path.Combine(DataRoot, "tmp");
        Directory.CreateDirectory(RegistryDir);
        Directory.CreateDirectory(TempDir);
        _predictionSlots = new SemaphoreSlim(Math.Max(1, _options.MaxConcurrentPredictions));

        foreach (var leftover in Directory.GetFileSystemEntries(TempDir)) TryDelete(leftover);
        foreach (var dir in Directory.GetDirectories(RegistryDir))
        {
            string name = Path.GetFileName(dir);
            if (!ModelNames.IsValid(name))
            {
                _log.LogWarning("Skipping the folder {Folder} in the registry: not a valid model name.", name);
                continue;
            }
            foreach (var trash in Directory.GetDirectories(dir, ".*")) TryDelete(trash);
            var state = new ModelState(name, dir);
            var active = JsonFiles.Read<ActiveRecord>(Path.Combine(dir, ActiveFile));
            state.ActiveVersion = active?.Version ?? 0;
            _models[name] = state;
        }
        _log.LogInformation("Registry {Dir}: {Count} model(s).", RegistryDir, _models.Count);
    }

    // ---------------------------------------------------------------- queries

    public List<ModelSummary> List() =>
        _models.Values.OrderBy(s => s.Name, StringComparer.OrdinalIgnoreCase)
            .Select(s => new ModelSummary { Model = s.Name, Active = s.ActiveVersion == 0 ? null : s.ActiveVersion, Versions = VersionNumbers(s).Count })
            .ToList();

    public ModelDetail Detail(string model)
    {
        var s = Require(model);
        var active = JsonFiles.Read<ActiveRecord>(Path.Combine(s.Dir, ActiveFile)) ?? new ActiveRecord();
        int activeVersion = s.ActiveVersion;
        var versions = new List<VersionInfo>();
        foreach (int v in VersionNumbers(s))
        {
            string dir = VersionDir(s, v);
            var rec = ReadImport(dir);
            versions.Add(new VersionInfo
            {
                Version = v,
                Active = v == activeVersion,
                ImportedUtc = rec?.ImportedUtc,
                Task = rec?.Task,
                ClassNames = rec?.ClassNames,
                Verified = rec?.Verified ?? false,
                Reason = rec == null ? "the import of this version did not finish" : rec.Reason,
                Check = rec?.Check,
                Report = ReportSummary(dir),
                Package = PackageBlock(dir),
                ModelSha256 = rec?.ModelSha256,
                ModelSizeBytes = rec?.ModelSizeBytes ?? 0,
            });
        }
        return new ModelDetail
        {
            Model = s.Name,
            Active = activeVersion == 0 ? null : new ActiveInfo { Version = activeVersion, ActivatedUtc = active.ActivatedUtc, By = active.By },
            ActiveError = activeVersion == 0 ? null : s.ActiveError,
            Versions = versions,
            History = active.History ?? new List<ActivationEntry>(),
        };
    }

    /// <summary>Throws 400 for an invalid name and 404 for an unknown model.</summary>
    public string CanonicalName(string model) => Require(model).Name;

    // ---------------------------------------------------------------- import

    /// <summary>
    /// Stores a package as the model's next version and checks it. The answer says whether the version is verified;
    /// a version that is not is kept for inspection but cannot be activated.
    /// </summary>
    public async Task<ImportRecord> ImportAsync(string model, Stream zip, string packageSha256, CancellationToken ct)
    {
        ThrowIfInvalidName(model);
        string incoming = Path.Combine(TempDir, "incoming-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(incoming);
        ModelState s;
        int version;
        string versionDir;
        ModelManifest manifest;
        try
        {
            SafeZip.Extract(zip, incoming, _options.MaxExtractedBytes, _options.MaxPackageEntries);
            string manifestPath = Path.Combine(incoming, ManifestFile);
            if (!File.Exists(manifestPath)) throw ApiException.BadRequest("bad_package", "The package has no manifest.json at its root.");
            try { manifest = ModelManifest.Load(manifestPath); }
            catch (Exception ex) when (ex is Newtonsoft.Json.JsonException or InvalidDataException)
            {
                throw ApiException.BadRequest("bad_package", "manifest.json could not be read: " + ex.Message);
            }

            s = GetOrCreate(model);
            await s.Lock.WaitAsync(ct);
            try
            {
                version = NextVersion(s);
                versionDir = VersionDir(s, version);
                Directory.Move(incoming, versionDir);
            }
            finally { s.Lock.Release(); }
        }
        catch
        {
            TryDelete(incoming);
            throw;
        }

        _log.LogInformation("Importing {Model} version {Version}.", s.Name, version);
        var (record, handle) = Check(s, version, versionDir, manifest, packageSha256);
        JsonFiles.WriteAtomic(Path.Combine(versionDir, ImportFile), record);
        if (handle != null)
        {
            await s.Lock.WaitAsync(CancellationToken.None);
            try { AddCached(s, handle); }
            finally { s.Lock.Release(); }
        }
        _log.LogInformation("{Model} version {Version}: verified {Verified}{Reason}.", s.Name, version, record.Verified,
            record.Reason == null ? "" : " (" + record.Reason + ")");
        return record;
    }

    private (ImportRecord, VersionHandle) Check(ModelState s, int version, string versionDir, ModelManifest manifest, string packageSha256)
    {
        var sw = Stopwatch.StartNew();
        var result = new CheckResult();
        var record = new ImportRecord
        {
            Model = s.Name,
            Version = version,
            Task = manifest.Task,
            ClassNames = manifest.ClassNames,
            Check = result,
            ImportedUtc = JsonFiles.UtcNow(),
            PackageSha256 = packageSha256,
        };
        VersionHandle handle = null;
        string reason = null;
        void Problem(string message) { reason ??= message; result.Problems.Add(message); }

        var problems = manifest.Validate();
        string modelFile = manifest.Model?.File;
        if (problems.Count > 0)
        {
            foreach (var p in problems) result.Problems.Add("manifest.json: " + p);
            reason = "manifest.json is not usable: " + string.Join(" ", problems);
        }
        else if (string.IsNullOrEmpty(modelFile) || modelFile != Path.GetFileName(modelFile) || modelFile.Contains("..", StringComparison.Ordinal))
        {
            Problem("manifest.json names the model file '" + modelFile + "'; it must be a plain file name at the package root.");
        }
        else if (!File.Exists(Path.Combine(versionDir, modelFile)))
        {
            Problem("The package has no " + modelFile + ".");
        }
        else
        {
            string modelPath = Path.Combine(versionDir, modelFile);
            record.ModelSha256 = OnnxModel.FileSha256(modelPath);
            record.ModelSizeBytes = new FileInfo(modelPath).Length;
            if (!string.Equals(record.ModelSha256, manifest.Model.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                Problem("The SHA-256 of " + modelFile + " is " + record.ModelSha256 + "; manifest.json says " + manifest.Model.Sha256 + ".");
            }
            else
            {
                try { handle = Load(s, version); }
                catch (Exception ex) { Problem("The model could not be loaded: " + ex.Message); }
                if (handle != null) RunCheckFile(result, versionDir, handle, record.ModelSha256, Problem);
            }
        }

        if (reason == null && result.Items > 0 && result.Agree < result.Items)
            reason = (result.Items - result.Agree) + " of " + result.Items + " check items disagree with the package's answers.";
        record.Verified = reason == null && result.Verifiable && result.Items > 0 && result.Agree == result.Items;
        record.Reason = record.Verified ? null : reason ?? "The package could not be verified.";
        result.Seconds = PackageCheck.Seconds(sw);
        return (record, handle);
    }

    private void RunCheckFile(CheckResult result, string versionDir, VersionHandle handle, string modelSha256, Action<string> problem)
    {
        string checkPath = Path.Combine(versionDir, CheckFileName);
        if (!File.Exists(checkPath)) { problem("Not verifiable: the package has no check.json."); return; }
        CheckFile check;
        try { check = JsonSerializer.Deserialize<CheckFile>(File.ReadAllBytes(checkPath), JsonFiles.Options); }
        catch (JsonException ex) { problem("Not verifiable: check.json could not be read: " + ex.Message); return; }
        if (check == null) { problem("Not verifiable: check.json is empty."); return; }
        if (check.Format != CheckFile.CurrentFormat) { problem("check.json has the format '" + check.Format + "'; '" + CheckFile.CurrentFormat + "' is expected."); return; }
        if (!string.IsNullOrEmpty(check.OnnxSha256) && !string.Equals(check.OnnxSha256, modelSha256, StringComparison.OrdinalIgnoreCase))
        {
            problem("check.json was made for another model: its onnxSha256 is " + check.OnnxSha256 + ", model.onnx has " + modelSha256 + ".");
            return;
        }
        if (check.Items == null || check.Items.Count == 0) { problem("Not verifiable: check.json has no items."); return; }
        PackageCheck.RunItems(result, versionDir, check, handle.Engine, _options.MaxImagePixels);
    }

    // ---------------------------------------------------------------- activation

    public async Task<ActivationResult> ActivateAsync(string model, int version, string by, CancellationToken ct)
    {
        var s = Require(model);
        await s.Lock.WaitAsync(ct);
        try
        {
            string dir = VersionDir(s, version);
            if (!Directory.Exists(dir)) throw ApiException.NotFound("unknown_version", "Model '" + s.Name + "' has no version " + version + ".");
            var rec = ReadImport(dir);
            if (rec == null || !rec.Verified)
                throw ApiException.Conflict("not_verified", "Version " + version + " of '" + s.Name + "' is not verified and cannot be activated: " +
                    (rec?.Reason ?? "its import did not finish."));

            int previous = s.ActiveVersion;
            var current = Volatile.Read(ref s.Active);
            var activeRecord = JsonFiles.Read<ActiveRecord>(Path.Combine(s.Dir, ActiveFile)) ?? new ActiveRecord();
            if (previous == version && current != null)
                return new ActivationResult { Model = s.Name, Active = Info(activeRecord, version), Previous = previous };

            VersionHandle handle;
            if (s.Cached.TryRemove(version, out var cached)) handle = cached;
            else if (current != null && current.Version == version) handle = current;
            else
            {
                try { handle = Load(s, version); }
                catch (Exception ex) { throw new ApiException(StatusCodes.Status500InternalServerError, "load_failed", "Version " + version + " of '" + s.Name + "' could not be loaded: " + ex.Message); }
            }

            string now = JsonFiles.UtcNow();
            by = string.IsNullOrWhiteSpace(by) ? "unknown" : by.Trim();
            activeRecord.Version = version;
            activeRecord.ActivatedUtc = now;
            activeRecord.By = by;
            activeRecord.History ??= new List<ActivationEntry>();
            activeRecord.History.Add(new ActivationEntry { Version = version, ActivatedUtc = now, By = by, Action = "activate" });
            try { JsonFiles.WriteAtomic(Path.Combine(s.Dir, ActiveFile), activeRecord); }
            catch
            {
                if (handle != current) AddCached(s, handle);
                throw;
            }

            var old = Interlocked.Exchange(ref s.Active, handle);
            s.ActiveVersion = version;
            s.ActiveError = null;
            if (old != null && old != handle) old.Retire();
            _log.LogInformation("{Model}: version {Version} activated by {By} (was {Previous}).", s.Name, version, by, previous == 0 ? "none" : previous.ToString());
            return new ActivationResult { Model = s.Name, Active = Info(activeRecord, version), Previous = previous == 0 ? null : previous };
        }
        finally { s.Lock.Release(); }
    }

    public async Task<ActivationResult> DeactivateAsync(string model, string by, CancellationToken ct)
    {
        var s = Require(model);
        await s.Lock.WaitAsync(ct);
        try
        {
            int previous = s.ActiveVersion;
            if (previous != 0)
            {
                var activeRecord = JsonFiles.Read<ActiveRecord>(Path.Combine(s.Dir, ActiveFile)) ?? new ActiveRecord();
                string now = JsonFiles.UtcNow();
                by = string.IsNullOrWhiteSpace(by) ? "unknown" : by.Trim();
                activeRecord.Version = null;
                activeRecord.ActivatedUtc = now;
                activeRecord.By = by;
                activeRecord.History ??= new List<ActivationEntry>();
                activeRecord.History.Add(new ActivationEntry { Version = null, ActivatedUtc = now, By = by, Action = "deactivate" });
                JsonFiles.WriteAtomic(Path.Combine(s.Dir, ActiveFile), activeRecord);
                _log.LogInformation("{Model}: deactivated by {By} (was version {Previous}).", s.Name, by, previous);
            }
            s.ActiveVersion = 0;
            s.ActiveError = null;
            Interlocked.Exchange(ref s.Active, null)?.Retire();
            return new ActivationResult { Model = s.Name, Active = null, Previous = previous == 0 ? null : previous };
        }
        finally { s.Lock.Release(); }
    }

    public async Task DeleteVersionAsync(string model, int version, CancellationToken ct)
    {
        var s = Require(model);
        await s.Lock.WaitAsync(ct);
        try
        {
            string dir = VersionDir(s, version);
            if (!Directory.Exists(dir)) throw ApiException.NotFound("unknown_version", "Model '" + s.Name + "' has no version " + version + ".");
            if (s.ActiveVersion == version)
                throw ApiException.Conflict("version_active", "Version " + version + " of '" + s.Name + "' is active; activate another version or deactivate the model first.");
            if (s.Cached.TryRemove(version, out var cached)) cached.Retire();

            string trash = Path.Combine(s.Dir, ".deleted-" + version + "-" + Guid.NewGuid().ToString("N"));
            Exception last = null;
            for (int attempt = 0; attempt < 10; attempt++)
            {
                try { Directory.Move(dir, trash); last = null; break; }
                catch (IOException ex) { last = ex; }
                catch (UnauthorizedAccessException ex) { last = ex; }
                await Task.Delay(50 * (attempt + 1), CancellationToken.None);
            }
            if (last != null)
                throw new ApiException(StatusCodes.Status500InternalServerError, "delete_failed", "Version " + version + " of '" + s.Name + "' could not be deleted: " + last.Message);
            TryDelete(trash);
            _log.LogInformation("{Model}: version {Version} deleted.", s.Name, version);
        }
        finally { s.Lock.Release(); }
    }

    // ---------------------------------------------------------------- prediction

    /// <summary>Runs one image on the active version, or on <paramref name="version"/> when given.</summary>
    public async Task<PredictOutcome> PredictAsync(string model, int? version, GrayImage image, CancellationToken ct)
    {
        var s = Require(model);
        await _predictionSlots.WaitAsync(ct);
        try
        {
            var handle = version == null ? await AcquireActiveAsync(s, ct) : await AcquireVersionAsync(s, version.Value, ct);
            try
            {
                var result = handle.Engine.Infer(image);
                return new PredictOutcome(handle.Model, handle.Version, handle.Manifest, result);
            }
            finally { handle.Release(); }
        }
        finally { _predictionSlots.Release(); }
    }

    private async Task<VersionHandle> AcquireActiveAsync(ModelState s, CancellationToken ct)
    {
        while (true)
        {
            var h = Volatile.Read(ref s.Active);
            if (h == null)
            {
                if (s.ActiveVersion == 0) throw NoActiveVersion(s);
                await EnsureActiveLoadedAsync(s, ct);
                h = Volatile.Read(ref s.Active);
                if (h == null)
                {
                    int configured = s.ActiveVersion;
                    if (configured == 0) throw NoActiveVersion(s);
                    throw new ApiException(StatusCodes.Status500InternalServerError, "active_version_unavailable",
                        "Version " + configured + " of '" + s.Name + "' is active but could not be loaded: " + s.ActiveError);
                }
            }
            // A failed acquire means the handle was replaced and disposed meanwhile; the next read sees its successor.
            if (h.TryAcquire()) return h;
        }
    }

    private static ApiException NoActiveVersion(ModelState s) =>
        ApiException.NotFound("no_active_version", "Model '" + s.Name + "' has no active version.");

    private async Task EnsureActiveLoadedAsync(ModelState s, CancellationToken ct)
    {
        await s.Lock.WaitAsync(ct);
        try { LoadActiveLocked(s); }
        finally { s.Lock.Release(); }
    }

    /// <summary>Loads the version active.json names, unless it is loaded or failed a moment ago. Call with the lock held.</summary>
    private void LoadActiveLocked(ModelState s)
    {
        int version = s.ActiveVersion;
        if (Volatile.Read(ref s.Active) != null || version == 0) return;
        if (s.ActiveError != null && DateTime.UtcNow - s.ActiveErrorUtc < LoadRetryDelay) return;
        try
        {
            var h = s.Cached.TryRemove(version, out var cached) ? cached : Load(s, version);
            Volatile.Write(ref s.Active, h);
            s.ActiveError = null;
            _log.LogInformation("{Model}: active version {Version} loaded.", s.Name, version);
        }
        catch (Exception ex)
        {
            s.ActiveError = ex.Message;
            s.ActiveErrorUtc = DateTime.UtcNow;
            _log.LogError(ex, "{Model}: active version {Version} could not be loaded.", s.Name, version);
        }
    }

    private async Task<VersionHandle> AcquireVersionAsync(ModelState s, int version, CancellationToken ct)
    {
        var active = Volatile.Read(ref s.Active);
        if (active != null && active.Version == version && active.TryAcquire()) return active;
        if (s.Cached.TryGetValue(version, out var cached) && cached.TryAcquire()) { cached.Touch(); return cached; }

        await s.Lock.WaitAsync(ct);
        try
        {
            if (!Directory.Exists(VersionDir(s, version))) throw ApiException.NotFound("unknown_version", "Model '" + s.Name + "' has no version " + version + ".");
            active = Volatile.Read(ref s.Active);
            if (active != null && active.Version == version && active.TryAcquire()) return active;
            if (s.Cached.TryGetValue(version, out cached) && cached.TryAcquire()) { cached.Touch(); return cached; }
            VersionHandle h;
            try { h = Load(s, version); }
            catch (Exception ex)
            {
                throw new ApiException(StatusCodes.Status500InternalServerError, "load_failed", "Version " + version + " of '" + s.Name + "' could not be loaded: " + ex.Message);
            }
            h.TryAcquire();
            AddCached(s, h);
            return h;
        }
        finally { s.Lock.Release(); }
    }

    /// <summary>Loads the active version of every model; called once in the background at start.</summary>
    public async Task LoadActiveVersionsAsync(CancellationToken ct)
    {
        foreach (var s in _models.Values.ToList())
        {
            if (ct.IsCancellationRequested) return;
            if (s.ActiveVersion == 0) continue;
            await EnsureActiveLoadedAsync(s, ct);
        }
    }

    // ---------------------------------------------------------------- helpers

    private VersionHandle Load(ModelState s, int version)
    {
        string dir = VersionDir(s, version);
        var engine = DefectInferenceEngine.Load(dir, new ModelLoadOptions { IntraOpThreads = Math.Max(0, _options.IntraOpThreads) });
        return new VersionHandle(s.Name, version, dir, engine);
    }

    /// <summary>Keeps a loaded, inactive version; the least recently used ones beyond the limit are retired. Call with the lock held.</summary>
    private void AddCached(ModelState s, VersionHandle h)
    {
        if (s.ActiveVersion == h.Version && Volatile.Read(ref s.Active) == null)
        {
            Volatile.Write(ref s.Active, h);
            return;
        }
        h.Touch();
        if (s.Cached.TryGetValue(h.Version, out var existing) && existing != h) existing.Retire();
        s.Cached[h.Version] = h;
        int limit = Math.Max(1, _options.MaxCachedTestVersions);
        while (s.Cached.Count > limit)
        {
            var oldest = s.Cached.Values.Where(c => c != h).OrderBy(c => c.LastUsed).FirstOrDefault();
            if (oldest == null) break;
            if (s.Cached.TryRemove(new KeyValuePair<int, VersionHandle>(oldest.Version, oldest))) oldest.Retire();
        }
    }

    private ModelState Require(string model)
    {
        ThrowIfInvalidName(model);
        if (_models.TryGetValue(model, out var s)) return s;
        throw ApiException.NotFound("unknown_model", "There is no model '" + model + "'.");
    }

    public static void ThrowIfInvalidName(string model)
    {
        string problem = ModelNames.Problem(model);
        if (problem != null) throw ApiException.BadRequest("invalid_model_name", problem);
    }

    private ModelState GetOrCreate(string model)
    {
        if (_models.TryGetValue(model, out var s)) return s;
        lock (_createLock)
        {
            if (_models.TryGetValue(model, out s)) return s;
            string dir = Path.Combine(RegistryDir, model);
            Directory.CreateDirectory(dir);
            if (!File.Exists(Path.Combine(dir, ModelFile)))
                JsonFiles.WriteAtomic(Path.Combine(dir, ModelFile), new ModelRecord { Model = model, CreatedUtc = JsonFiles.UtcNow(), LastVersion = 0 });
            s = new ModelState(model, dir);
            _models[model] = s;
            _log.LogInformation("New model {Model}.", model);
            return s;
        }
    }

    /// <summary>The next version number: never reused, even after a version is deleted. Call with the lock held.</summary>
    private static int NextVersion(ModelState s)
    {
        string path = Path.Combine(s.Dir, ModelFile);
        var rec = JsonFiles.Read<ModelRecord>(path) ?? new ModelRecord { Model = s.Name, CreatedUtc = JsonFiles.UtcNow() };
        int last = Math.Max(rec.LastVersion, VersionNumbers(s).DefaultIfEmpty(0).Max());
        rec.LastVersion = last + 1;
        JsonFiles.WriteAtomic(path, rec);
        return rec.LastVersion;
    }

    private static List<int> VersionNumbers(ModelState s)
    {
        if (!Directory.Exists(s.Dir)) return new List<int>();
        return Directory.GetDirectories(s.Dir)
            .Select(Path.GetFileName)
            .Select(n => int.TryParse(n, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int v) && v > 0 &&
                         n == v.ToString(System.Globalization.CultureInfo.InvariantCulture) ? v : 0)
            .Where(v => v > 0)
            .OrderBy(v => v)
            .ToList();
    }

    private static string VersionDir(ModelState s, int version) =>
        Path.Combine(s.Dir, version.ToString(System.Globalization.CultureInfo.InvariantCulture));

    private static ImportRecord ReadImport(string versionDir)
    {
        try { return JsonFiles.Read<ImportRecord>(Path.Combine(versionDir, ImportFile)); }
        catch (JsonException) { return null; }
    }

    private static ActiveInfo Info(ActiveRecord r, int version) =>
        new() { Version = version, ActivatedUtc = r.ActivatedUtc, By = r.By };

    /// <summary>report.json without the per-class table and the confusion matrix; null when the package has none.</summary>
    private static JsonObject ReportSummary(string versionDir)
    {
        string path = Path.Combine(versionDir, ReportFile);
        if (!File.Exists(path)) return null;
        try
        {
            if (JsonNode.Parse(File.ReadAllBytes(path)) is not JsonObject report) return null;
            var summary = new JsonObject();
            foreach (var key in new[] { "format", "task", "classNames", "splits", "boxes", "val", "training", "warnings" })
                if (report[key] != null) summary[key] = report[key].DeepClone();
            if (report["test"] is JsonObject test)
            {
                var t = new JsonObject();
                foreach (var kv in test)
                    if (kv.Key != "perClass" && kv.Key != "confusion") t[kv.Key] = kv.Value?.DeepClone();
                summary["test"] = t;
            }
            return summary;
        }
        catch (JsonException ex) { return new JsonObject { ["error"] = "report.json could not be read: " + ex.Message }; }
    }

    /// <summary>The manifest's "package" block (job, dataset, base model, trainer), as written.</summary>
    private static JsonObject PackageBlock(string versionDir)
    {
        string path = Path.Combine(versionDir, ManifestFile);
        if (!File.Exists(path)) return null;
        try { return (JsonNode.Parse(File.ReadAllBytes(path)) as JsonObject)?["package"]?.DeepClone() as JsonObject; }
        catch (JsonException) { return null; }
    }

    public string NewTempPath(string prefix) => Path.Combine(TempDir, prefix + Guid.NewGuid().ToString("N"));

    public static string Sha256OfFile(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return Convert.ToHexStringLower(SHA256.HashData(fs));
    }

    private void TryDelete(string path)
    {
        try
        {
            if (Directory.Exists(path)) Directory.Delete(path, recursive: true);
            else if (File.Exists(path)) File.Delete(path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            _log.LogWarning("Could not delete {Path}: {Message}", path, ex.Message);
        }
    }

    /// <summary>For tests and diagnostics: the loaded handle of a version, if any.</summary>
    internal VersionHandle LoadedHandle(string model, int version)
    {
        if (!_models.TryGetValue(model, out var s)) return null;
        var active = Volatile.Read(ref s.Active);
        if (active != null && active.Version == version) return active;
        return s.Cached.TryGetValue(version, out var c) ? c : null;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (var s in _models.Values)
        {
            Interlocked.Exchange(ref s.Active, null)?.Retire();
            foreach (var key in s.Cached.Keys.ToList())
                if (s.Cached.TryRemove(key, out var h)) h.Retire();
        }
    }
}
