using System.Runtime.InteropServices;
using DefectYolo.Engine;

namespace DefectYolo.Inference.Imaging;

/// <summary>
/// Turns image bytes into the engine's 8-bit grey image. PNG, JPEG and BMP are decoded with the Windows Imaging
/// Component, without colour management:
/// <list type="bullet">
/// <item>8-bit grey is taken as it is;</item>
/// <item>16-bit grey keeps the high byte;</item>
/// <item>anything else is converted to BGRA and then to grey with the ITU-R BT.601 weights in fixed point,
/// <c>(4899 R + 9617 G + 1868 B + 8192) &gt;&gt; 14</c>, the same formula as OpenCV's BGR2GRAY. Alpha is ignored.</item>
/// </list>
/// For PNG and BMP the result is exact, so it equals what any other correct decoder gives. JPEG decoders may differ
/// slightly from each other.
/// </summary>
public static class ImageDecoder
{
    public const string Png = "png";
    public const string Jpeg = "jpeg";
    public const string Bmp = "bmp";

    /// <summary>"png", "jpeg", "bmp" from the first bytes, or null.</summary>
    public static string Sniff(ReadOnlySpan<byte> data)
    {
        if (data.Length >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47 &&
            data[4] == 0x0D && data[5] == 0x0A && data[6] == 0x1A && data[7] == 0x0A) return Png;
        if (data.Length >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) return Jpeg;
        if (data.Length >= 2 && data[0] == (byte)'B' && data[1] == (byte)'M') return Bmp;
        return null;
    }

    /// <summary>Decodes PNG, JPEG or BMP bytes. Throws <see cref="InvalidDataException"/> for anything else or a broken file.</summary>
    public static GrayImage Decode(byte[] data, long maxPixels = long.MaxValue)
    {
        if (data == null || data.Length == 0) throw new InvalidDataException("The image is empty.");
        string format = Sniff(data) ?? throw new InvalidDataException("Not a PNG, JPEG or BMP image.");
        if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException("Image decoding uses the Windows Imaging Component.");

        var pin = GCHandle.Alloc(data, GCHandleType.Pinned);
        Wic.IWICImagingFactory factory = null;
        Wic.IWICStream stream = null;
        Wic.IWICBitmapDecoder decoder = null;
        Wic.IWICBitmapFrameDecode frame = null;
        Wic.IWICFormatConverter converter = null;
        try
        {
            factory = Wic.CreateFactory();
            Wic.Check(factory.CreateStream(out stream), "Creating a stream");
            Wic.Check(stream.InitializeFromMemory(pin.AddrOfPinnedObject(), data.Length), "Reading the image");
            Wic.Check(factory.CreateDecoderFromStream(stream, IntPtr.Zero, Wic.DecodeMetadataCacheOnDemand, out decoder), "Decoding the " + format.ToUpperInvariant() + " image");
            Wic.Check(decoder.GetFrame(0, out frame), "Reading the first frame of the " + format.ToUpperInvariant() + " image");
            Wic.Check(frame.GetSize(out int w, out int h), "Reading the image size");
            if (w <= 0 || h <= 0) throw new InvalidDataException("The image has no pixels.");
            if ((long)w * h > maxPixels) throw new InvalidDataException("The image has " + ((long)w * h) + " pixels; at most " + maxPixels + " are accepted.");
            Wic.Check(frame.GetPixelFormat(out Guid pixelFormat), "Reading the pixel format");

            var grey = new byte[checked(w * h)];
            if (pixelFormat == Wic.PixelFormat8bppGray)
            {
                CopyPixels(frame, grey, w);
            }
            else if (pixelFormat == Wic.PixelFormat16bppGray)
            {
                var g16 = new ushort[w * h];
                CopyPixels(frame, g16, checked(w * 2));
                for (int i = 0; i < g16.Length; i++) grey[i] = (byte)(g16[i] >> 8);
            }
            else
            {
                Wic.Check(factory.CreateFormatConverter(out converter), "Creating a pixel format converter");
                Guid bgra = Wic.PixelFormat32bppBGRA;
                Wic.Check(converter.Initialize(frame, ref bgra, Wic.BitmapDitherTypeNone, IntPtr.Zero, 0.0, Wic.BitmapPaletteTypeCustom), "Converting the pixels");
                var px = new byte[checked(w * h * 4)];
                var pxPin = GCHandle.Alloc(px, GCHandleType.Pinned);
                try { Wic.Check(converter.CopyPixels(IntPtr.Zero, checked(w * 4), px.Length, pxPin.AddrOfPinnedObject()), "Copying the pixels"); }
                finally { pxPin.Free(); }
                for (int i = 0, p = 0; i < grey.Length; i++, p += 4)
                {
                    int b = px[p], g = px[p + 1], r = px[p + 2];
                    // BT.601 luma in fixed point (OpenCV COLOR_BGR2GRAY); equal channels give the same value.
                    grey[i] = (byte)((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);
                }
            }
            return new GrayImage(w, h, grey);
        }
        catch (COMException ex)
        {
            throw new InvalidDataException("The image could not be decoded: " + ex.Message, ex);
        }
        catch (InvalidCastException ex)
        {
            throw new InvalidDataException("The image could not be decoded: " + ex.Message, ex);
        }
        finally
        {
            Wic.Release(converter);
            Wic.Release(frame);
            Wic.Release(decoder);
            Wic.Release(stream);
            Wic.Release(factory);
            pin.Free();
        }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static void CopyPixels<T>(Wic.IWICBitmapFrameDecode frame, T[] buffer, int stride) where T : unmanaged
    {
        var pin = GCHandle.Alloc(buffer, GCHandleType.Pinned);
        try
        {
            int bytes = checked(buffer.Length * Marshal.SizeOf<T>());
            Wic.Check(frame.CopyPixels(IntPtr.Zero, stride, bytes, pin.AddrOfPinnedObject()), "Copying the pixels");
        }
        finally { pin.Free(); }
    }

    /// <summary>Raw 8-bit grey, row-major, exactly width x height bytes.</summary>
    public static GrayImage FromRaw(byte[] data, int width, int height, long maxPixels = long.MaxValue)
    {
        if (width <= 0 || height <= 0) throw new InvalidDataException("width and height must be positive.");
        if ((long)width * height > maxPixels) throw new InvalidDataException("The image has " + ((long)width * height) + " pixels; at most " + maxPixels + " are accepted.");
        if (data == null || data.LongLength != (long)width * height)
            throw new InvalidDataException("Raw grey body has " + (data?.LongLength ?? 0) + " bytes; width " + width + " x height " + height + " needs " + ((long)width * height) + ".");
        return new GrayImage(width, height, data);
    }
}
