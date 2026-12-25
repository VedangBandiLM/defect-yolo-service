using System.IO.Compression;
using DefectYolo.Inference.Api;

namespace DefectYolo.Inference.Registry;

/// <summary>
/// Unpacks a package zip without trusting it. Every entry name is checked before anything is written: relative,
/// no "..", no drive letter or colon, no empty, "." or reserved segment, no duplicates (ignoring case). Sizes are
/// counted while copying, not taken from the zip headers.
/// </summary>
public static class SafeZip
{
    private static readonly char[] InvalidNameChars = Path.GetInvalidFileNameChars();

    /// <summary>The entry name as a relative path with the platform separator, or an exception saying why it is refused.</summary>
    public static string CheckEntryName(string name)
    {
        if (string.IsNullOrEmpty(name)) throw Unsafe(name, "it is empty");
        if (name.IndexOf('\0') >= 0) throw Unsafe(name, "it contains a NUL character");
        string n = name.Replace('\\', '/');
        if (n.StartsWith('/')) throw Unsafe(name, "it is an absolute path");
        if (n.Contains(':')) throw Unsafe(name, "it contains ':' (a drive letter or a stream name)");
        if (n.Contains("..", StringComparison.Ordinal)) throw Unsafe(name, "it contains '..'");
        bool isDirectory = n.EndsWith('/');
        string[] parts = (isDirectory ? n[..^1] : n).Split('/');
        foreach (var p in parts)
        {
            if (p.Length == 0) throw Unsafe(name, "it has an empty path segment");
            if (p == ".") throw Unsafe(name, "it has a '.' segment");
            if (p.EndsWith('.') || p.EndsWith(' ')) throw Unsafe(name, "a segment ends with '.' or a space");
            if (p.IndexOfAny(InvalidNameChars) >= 0) throw Unsafe(name, "it contains a character that is not allowed in a file name");
            if (ModelNames.IsReservedDeviceName(p)) throw Unsafe(name, "it uses a reserved device name");
        }
        if (Path.IsPathRooted(n)) throw Unsafe(name, "it is an absolute path");
        return string.Join(Path.DirectorySeparatorChar, parts);
    }

    /// <summary>Unpacks <paramref name="zipStream"/> into <paramref name="targetDir"/>, which must exist and be empty.</summary>
    public static void Extract(Stream zipStream, string targetDir, long maxBytes, int maxEntries)
    {
        ZipArchive zip;
        try { zip = new ZipArchive(zipStream, ZipArchiveMode.Read, leaveOpen: true); }
        catch (InvalidDataException ex) { throw ApiException.BadRequest("bad_package", "The package is not a valid zip file: " + ex.Message); }

        using (zip)
        {
            if (zip.Entries.Count > maxEntries)
                throw ApiException.BadRequest("bad_package", "The package has " + zip.Entries.Count + " entries; at most " + maxEntries + " are accepted.");

            string root = Path.GetFullPath(targetDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var plan = new List<(ZipArchiveEntry Entry, string Destination, bool IsDirectory)>();
            foreach (var e in zip.Entries)
            {
                string rel = CheckEntryName(e.FullName);
                if (!seen.Add(rel)) throw Unsafe(e.FullName, "the package holds it twice");
                string dest = Path.GetFullPath(Path.Combine(root, rel));
                if (!dest.StartsWith(root, StringComparison.OrdinalIgnoreCase)) throw Unsafe(e.FullName, "it points outside the package folder");
                plan.Add((e, dest, e.FullName.EndsWith('/') || e.FullName.EndsWith('\\')));
            }

            long total = 0;
            var buffer = new byte[81920];
            foreach (var (entry, dest, isDirectory) in plan)
            {
                if (isDirectory) { Directory.CreateDirectory(dest); continue; }
                Directory.CreateDirectory(Path.GetDirectoryName(dest));
                try
                {
                    using var src = entry.Open();
                    using var dst = new FileStream(dest, FileMode.CreateNew, FileAccess.Write);
                    int n;
                    while ((n = src.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        total += n;
                        if (total > maxBytes)
                            throw new ApiException(StatusCodes.Status413PayloadTooLarge, "too_large", "The package unpacks to more than " + maxBytes + " bytes.");
                        dst.Write(buffer, 0, n);
                    }
                }
                catch (InvalidDataException ex)
                {
                    throw ApiException.BadRequest("bad_package", "The zip entry '" + entry.FullName + "' could not be read: " + ex.Message);
                }
            }
        }
    }

    private static ApiException Unsafe(string name, string why) =>
        ApiException.BadRequest("unsafe_path", "The zip entry '" + (name ?? "") + "' is refused: " + why + ".");
}
