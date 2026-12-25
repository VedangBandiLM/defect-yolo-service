using System.Text.RegularExpressions;

namespace DefectYolo.Inference.Registry;

/// <summary>
/// Model names become folder names, so they are checked strictly: the contract's <c>[A-Za-z0-9._ -]{1,64}</c>, and
/// in addition nothing Windows would reinterpret: no "..", no leading dot or space, no trailing dot or space, and no
/// reserved device name (CON, NUL, COM1, ...). Names are compared without regard to case, as Windows folders are.
/// </summary>
public static partial class ModelNames
{
    [GeneratedRegex("^[A-Za-z0-9._ -]{1,64}$", RegexOptions.CultureInvariant)]
    private static partial Regex Allowed();

    private static readonly HashSet<string> ReservedDeviceNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "CON", "PRN", "AUX", "NUL",
        "COM0", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT0", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    };

    /// <summary>Why the name is refused, or null when it is fine.</summary>
    public static string Problem(string name)
    {
        if (string.IsNullOrEmpty(name)) return "The model name is empty.";
        if (!Allowed().IsMatch(name)) return "The model name '" + Shorten(name) + "' must be 1 to 64 characters of A-Z, a-z, 0-9, '.', '_', ' ' and '-'.";
        if (name.Contains("..", StringComparison.Ordinal)) return "The model name must not contain '..'.";
        if (name[0] == '.' || name[0] == ' ') return "The model name must not start with '.' or a space.";
        if (name[^1] == '.' || name[^1] == ' ') return "The model name must not end with '.' or a space.";
        if (IsReservedDeviceName(name)) return "'" + name + "' is a reserved device name on Windows.";
        return null;
    }

    /// <summary>True for CON, NUL, COM1 and the like, also with an extension ("nul.txt"), which Windows treats as the device.</summary>
    public static bool IsReservedDeviceName(string segment)
    {
        if (string.IsNullOrEmpty(segment)) return false;
        string stem = segment.Split('.')[0].TrimEnd();
        return ReservedDeviceNames.Contains(stem);
    }

    public static bool IsValid(string name) => Problem(name) == null;

    private static string Shorten(string s) => s.Length <= 80 ? s : s.Substring(0, 80) + "...";
}
