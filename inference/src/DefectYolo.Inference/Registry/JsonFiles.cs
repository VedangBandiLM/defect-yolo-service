using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace DefectYolo.Inference.Registry;

/// <summary>JSON as the contract wants it: UTF-8 without BOM, camelCase. Files are replaced atomically.</summary>
public static class JsonFiles
{
    public static readonly JsonSerializerOptions Options = Configure(new JsonSerializerOptions(JsonSerializerDefaults.Web) { WriteIndented = true });

    /// <summary>The web defaults plus named floating-point literals, so a stray NaN cannot break an answer.</summary>
    public static JsonSerializerOptions Configure(JsonSerializerOptions o)
    {
        o.PropertyNamingPolicy = JsonNamingPolicy.CamelCase;
        o.PropertyNameCaseInsensitive = true;
        o.NumberHandling = JsonNumberHandling.AllowReadingFromString | JsonNumberHandling.AllowNamedFloatingPointLiterals;
        return o;
    }

    public static T Read<T>(string path) where T : class =>
        File.Exists(path) ? JsonSerializer.Deserialize<T>(File.ReadAllBytes(path), Options) : null;

    public static void WriteAtomic<T>(string path, T value)
    {
        string tmp = path + ".tmp-" + Guid.NewGuid().ToString("N");
        File.WriteAllBytes(tmp, JsonSerializer.SerializeToUtf8Bytes(value, Options));
        File.Move(tmp, path, overwrite: true);
    }

    public static string UtcNow() => DateTime.UtcNow.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);
}
