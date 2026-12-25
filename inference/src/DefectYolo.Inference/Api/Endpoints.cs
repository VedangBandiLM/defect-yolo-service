using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using DefectYolo.Engine;
using DefectYolo.Inference.Imaging;
using DefectYolo.Inference.Registry;
using Microsoft.ML.OnnxRuntime;

namespace DefectYolo.Inference.Api;

/// <summary>The HTTP API of docs/CONTRACT.md section 4.</summary>
public static class Endpoints
{
    public const string ServiceName = "defect-yolo-inference";
    public const int Protocol = 1;

    private sealed class ImportPathRequest { public string Path { get; set; } }
    private sealed class ActivateRequest { public int? Version { get; set; } public string By { get; set; } }
    private sealed class DeactivateRequest { public string By { get; set; } }

    public static void MapInferenceApi(this WebApplication app)
    {
        var v1 = app.MapGroup("/v1");

        v1.MapGet("/health", (ModelRegistry registry) => Results.Json(new { ok = true, models = registry.ModelCount }));

        v1.MapGet("/info", (ModelRegistry registry) =>
        {
            var env = OrtEnv.Instance();
            return Results.Json(new
            {
                service = ServiceName,
                version = typeof(Endpoints).Assembly.GetName().Version?.ToString(3) ?? "1.0.0",
                protocol = Protocol,
                onnxRuntime = env.GetVersionString(),
                executionProvider = "CPU",
                providersInLibrary = env.GetAvailableProviders(),
                tasks = new[] { ModelManifest.TaskClassify, ModelManifest.TaskSegment, ModelManifest.TaskDetect },
                intraOpThreads = registry.Options.IntraOpThreads,
                maxConcurrentPredictions = registry.Options.MaxConcurrentPredictions,
                dataRoot = registry.DataRoot,
            });
        });

        v1.MapGet("/models", (ModelRegistry registry) => Results.Json(registry.List()));

        v1.MapGet("/models/{model}", (string model, ModelRegistry registry) =>
            Handle(() => Task.FromResult(Results.Json(registry.Detail(model)))));

        v1.MapPost("/models/{model}/import", (string model, HttpRequest request, ModelRegistry registry, CancellationToken ct) =>
            Handle(() => ImportAsync(model, request, registry, ct)));

        v1.MapPost("/models/{model}/activate", (string model, HttpRequest request, ModelRegistry registry, CancellationToken ct) =>
            Handle(async () =>
            {
                ModelRegistry.ThrowIfInvalidName(model);
                var body = await ReadJsonAsync<ActivateRequest>(request, required: true, ct);
                if (body?.Version == null || body.Version <= 0) throw ApiException.BadRequest("bad_request", "The body needs \"version\": a positive whole number.");
                return Results.Json(await registry.ActivateAsync(model, body.Version.Value, body.By, ct));
            }));

        v1.MapPost("/models/{model}/deactivate", (string model, HttpRequest request, ModelRegistry registry, CancellationToken ct) =>
            Handle(async () =>
            {
                ModelRegistry.ThrowIfInvalidName(model);
                var body = await ReadJsonAsync<DeactivateRequest>(request, required: false, ct);
                return Results.Json(await registry.DeactivateAsync(model, body?.By, ct));
            }));

        v1.MapDelete("/models/{model}/versions/{version}", (string model, string version, ModelRegistry registry, CancellationToken ct) =>
            Handle(async () =>
            {
                ModelRegistry.ThrowIfInvalidName(model);
                int v = ParseVersion(version, "version");
                await registry.DeleteVersionAsync(model, v, ct);
                return Results.Json(new { model = registry.CanonicalName(model), version = v, deleted = true });
            }));

        v1.MapPost("/models/{model}/predict", PredictAsync);
    }

    // ---------------------------------------------------------------- import

    private static async Task<IResult> ImportAsync(string model, HttpRequest request, ModelRegistry registry, CancellationToken ct)
    {
        ModelRegistry.ThrowIfInvalidName(model);
        var options = registry.Options;
        if (IsJson(request.ContentType))
        {
            var body = await ReadJsonAsync<ImportPathRequest>(request, required: true, ct);
            if (!options.AllowPathImport) throw new ApiException(StatusCodes.Status403Forbidden, "path_import_disabled", "Importing from a path is turned off (Inference:AllowPathImport).");
            string path = body?.Path;
            if (string.IsNullOrWhiteSpace(path) || !Path.IsPathFullyQualified(path))
                throw ApiException.BadRequest("bad_request", "\"path\" must be the full path of a package zip on this computer.");
            if (!File.Exists(path)) throw ApiException.BadRequest("bad_request", "The file named by \"path\" does not exist: " + path);
            if (new FileInfo(path).Length > options.MaxPackageBytes)
                throw new ApiException(StatusCodes.Status413PayloadTooLarge, "too_large", "The package is larger than " + options.MaxPackageBytes + " bytes.");
            string sha = ModelRegistry.Sha256OfFile(path);
            await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            return Results.Json(await registry.ImportAsync(model, fs, sha, ct));
        }

        string tmp = registry.NewTempPath("upload-");
        try
        {
            string sha;
            await using (var file = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write))
            using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
            {
                var buffer = new byte[81920];
                long total = 0;
                int n;
                while ((n = await request.Body.ReadAsync(buffer, ct)) > 0)
                {
                    total += n;
                    if (total > options.MaxPackageBytes)
                        throw new ApiException(StatusCodes.Status413PayloadTooLarge, "too_large", "The package is larger than " + options.MaxPackageBytes + " bytes.");
                    hash.AppendData(buffer, 0, n);
                    await file.WriteAsync(buffer.AsMemory(0, n), ct);
                }
                if (total == 0) throw ApiException.BadRequest("bad_package", "The body is empty: send the package zip, or { \"path\": \"...\" } as application/json.");
                sha = Convert.ToHexStringLower(hash.GetHashAndReset());
            }
            await using var fs = new FileStream(tmp, FileMode.Open, FileAccess.Read, FileShare.Read);
            return Results.Json(await registry.ImportAsync(model, fs, sha, ct));
        }
        finally
        {
            try { File.Delete(tmp); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }

    // ---------------------------------------------------------------- predict

    private static async Task<IResult> PredictAsync(string model, HttpRequest request, ModelRegistry registry, ILoggerFactory loggers, CancellationToken ct)
    {
        try
        {
            string canonical = registry.CanonicalName(model);
            int? version = request.Query.ContainsKey("version") ? ParseVersion(request.Query["version"], "version") : null;
            byte[] body = await ReadBodyAsync(request, registry.Options.MaxImageBytes, ct);
            var sw = Stopwatch.StartNew();
            var image = DecodeBody(request, body, registry.Options.MaxImagePixels);
            double decodeMs = sw.Elapsed.TotalMilliseconds;

            var outcome = await registry.PredictAsync(canonical, version, image, ct);
            var answer = PredictResponse.From(outcome, decodeMs, sw.Elapsed.TotalMilliseconds);
            if (answer == null)
                return Results.Json(new PredictError { Error = outcome.Result.Error ?? "inference failed", Code = "inference_failed" }, statusCode: StatusCodes.Status500InternalServerError);
            return Results.Json(answer);
        }
        catch (ApiException ex)
        {
            return Results.Json(new PredictError { Error = ex.Message, Code = ex.Code }, statusCode: ex.Status);
        }
        catch (BadHttpRequestException ex)
        {
            return Results.Json(new PredictError { Error = ex.Message, Code = CodeFor(ex) }, statusCode: ex.StatusCode);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            return Results.Json(new PredictError { Error = "The request was cancelled.", Code = "cancelled" }, statusCode: 499);
        }
        catch (Exception ex)
        {
            loggers.CreateLogger("Predict").LogError(ex, "Prediction for {Model} failed.", model);
            return Results.Json(new PredictError { Error = ex.GetType().Name + ": " + ex.Message, Code = "internal" }, statusCode: StatusCodes.Status500InternalServerError);
        }
    }

    private static GrayImage DecodeBody(HttpRequest request, byte[] body, long maxPixels)
    {
        string type = (request.ContentType ?? "").Split(';')[0].Trim().ToLowerInvariant();
        bool hasSize = request.Query.ContainsKey("width") || request.Query.ContainsKey("height");
        try
        {
            if (type.StartsWith("image/", StringComparison.Ordinal)) return ImageDecoder.Decode(body, maxPixels);
            if (type == "application/octet-stream" || type.Length == 0)
            {
                if (hasSize)
                {
                    int w = ParseSize(request.Query["width"], "width"), h = ParseSize(request.Query["height"], "height");
                    return ImageDecoder.FromRaw(body, w, h, maxPixels);
                }
                if (ImageDecoder.Sniff(body) != null) return ImageDecoder.Decode(body, maxPixels);
                throw ApiException.BadRequest("bad_image", "Raw 8-bit grey needs ?width=&height=; otherwise send PNG, JPEG or BMP with Content-Type image/*.");
            }
        }
        catch (InvalidDataException ex)
        {
            throw ApiException.BadRequest("bad_image", ex.Message);
        }
        throw new ApiException(StatusCodes.Status415UnsupportedMediaType, "unsupported_media_type",
            "Content-Type '" + request.ContentType + "' is not accepted: send image/* (PNG, JPEG or BMP), or application/octet-stream with ?width=&height=.");
    }

    private static async Task<byte[]> ReadBodyAsync(HttpRequest request, long maxBytes, CancellationToken ct)
    {
        if (request.ContentLength > maxBytes)
            throw new ApiException(StatusCodes.Status413PayloadTooLarge, "too_large", "The image is larger than " + maxBytes + " bytes.");
        using var ms = new MemoryStream(request.ContentLength is > 0 and <= int.MaxValue ? (int)request.ContentLength.Value : 0);
        var buffer = new byte[81920];
        int n;
        while ((n = await request.Body.ReadAsync(buffer, ct)) > 0)
        {
            if (ms.Length + n > maxBytes)
                throw new ApiException(StatusCodes.Status413PayloadTooLarge, "too_large", "The image is larger than " + maxBytes + " bytes.");
            ms.Write(buffer, 0, n);
        }
        if (ms.Length == 0) throw ApiException.BadRequest("bad_image", "The body is empty: send one image.");
        return ms.ToArray();
    }

    // ---------------------------------------------------------------- helpers

    private static async Task<IResult> Handle(Func<Task<IResult>> action)
    {
        try { return await action(); }
        catch (ApiException ex) { return Results.Json(new { error = ex.Message, code = ex.Code }, statusCode: ex.Status); }
        catch (BadHttpRequestException ex) { return Results.Json(new { error = ex.Message, code = CodeFor(ex) }, statusCode: ex.StatusCode); }
    }

    public static string CodeFor(BadHttpRequestException ex) =>
        ex.StatusCode == StatusCodes.Status413PayloadTooLarge ? "too_large" : "bad_request";

    /// <summary>
    /// Last line of defence: an unexpected exception still gets the contract's <c>{ "error", "code" }</c> answer
    /// (with <c>"status": "error"</c> on predict) instead of an empty 500.
    /// </summary>
    public static void UseJsonErrors(this WebApplication app)
    {
        var log = app.Services.GetRequiredService<ILoggerFactory>().CreateLogger("Errors");
        app.Use(async (context, next) =>
        {
            try { await next(context); }
            catch (Exception ex) when (!context.Response.HasStarted && !context.RequestAborted.IsCancellationRequested)
            {
                int status = ex is BadHttpRequestException bad ? bad.StatusCode : StatusCodes.Status500InternalServerError;
                string code = ex is BadHttpRequestException b2 ? CodeFor(b2) : "internal";
                if (status >= 500) log.LogError(ex, "{Method} {Path} failed.", context.Request.Method, context.Request.Path);
                context.Response.Clear();
                context.Response.StatusCode = status;
                bool predict = context.Request.Path.Value?.EndsWith("/predict", StringComparison.OrdinalIgnoreCase) == true;
                object body = predict
                    ? new PredictError { Error = ex.Message, Code = code }
                    : new { error = ex.Message, code };
                await context.Response.WriteAsJsonAsync(body, body.GetType(), JsonFiles.Configure(new JsonSerializerOptions(JsonSerializerDefaults.Web)));
            }
        });
    }

    private const int MaxJsonBodyBytes = 1 << 20;

    private static async Task<T> ReadJsonAsync<T>(HttpRequest request, bool required, CancellationToken ct) where T : class
    {
        using var ms = new MemoryStream();
        var buffer = new byte[8192];
        int n;
        while ((n = await request.Body.ReadAsync(buffer, ct)) > 0)
        {
            if (ms.Length + n > MaxJsonBodyBytes) throw new ApiException(StatusCodes.Status413PayloadTooLarge, "too_large", "The JSON body is larger than 1 MiB.");
            ms.Write(buffer, 0, n);
        }
        if (ms.Length == 0)
        {
            if (required) throw ApiException.BadRequest("bad_request", "The body is empty; a JSON object is expected.");
            return null;
        }
        try { return JsonSerializer.Deserialize<T>(ms.ToArray(), JsonFiles.Options); }
        catch (JsonException ex) { throw ApiException.BadRequest("bad_request", "The body is not valid JSON for this call: " + ex.Message); }
    }

    private static bool IsJson(string contentType) =>
        contentType != null && contentType.Split(';')[0].Trim().EndsWith("json", StringComparison.OrdinalIgnoreCase);

    private static int ParseVersion(string text, string name)
    {
        if (int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int v) && v > 0) return v;
        throw ApiException.BadRequest("bad_request", "'" + name + "' must be a positive whole number, not '" + text + "'.");
    }

    private static int ParseSize(string text, string name)
    {
        if (int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int v) && v > 0) return v;
        throw ApiException.BadRequest("bad_image", "'" + name + "' must be a positive whole number for raw grey, not '" + text + "'.");
    }
}
