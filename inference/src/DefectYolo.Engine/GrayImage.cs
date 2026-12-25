using System;
using System.Security.Cryptography;
using System.Text;

namespace DefectYolo.Engine
{
    /// <summary>
    /// An 8-bit single-channel image, row-major, top row first, no row padding.
    /// This is the only image type the engine accepts: decoding files is the host's job
    /// (the inference service decodes PNG, JPEG and BMP; a client may already hold the camera crop as bytes).
    /// </summary>
    public sealed class GrayImage
    {
        public int Width { get; }
        public int Height { get; }
        /// <summary>Width * Height bytes. Never modified by the engine.</summary>
        public byte[] Pixels { get; }

        public GrayImage(int width, int height, byte[] pixels)
        {
            if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Image size must be positive.");
            if (pixels == null) throw new ArgumentNullException(nameof(pixels));
            if (pixels.LongLength != (long)width * height)
                throw new ArgumentException("Pixel buffer holds " + pixels.LongLength + " bytes, expected " + ((long)width * height) + ".", nameof(pixels));
            Width = width;
            Height = height;
            Pixels = pixels;
        }

        public byte this[int x, int y] => Pixels[y * Width + x];

        /// <summary>SHA-256 over the size and the pixels: equal for exact duplicates, whatever the file format.</summary>
        public string PixelHash()
        {
            using (var sha = SHA256.Create())
            {
                var header = new byte[8];
                BitConverter.GetBytes(Width).CopyTo(header, 0);
                BitConverter.GetBytes(Height).CopyTo(header, 4);
                sha.TransformBlock(header, 0, 8, null, 0);
                sha.TransformFinalBlock(Pixels, 0, Pixels.Length);
                return Hex(sha.Hash);
            }
        }

        /// <summary>Lower-case hexadecimal.</summary>
        public static string Hex(byte[] bytes)
        {
            var sb = new StringBuilder(bytes.Length * 2);
            foreach (var b in bytes) sb.Append(b.ToString("x2"));
            return sb.ToString();
        }
    }
}
