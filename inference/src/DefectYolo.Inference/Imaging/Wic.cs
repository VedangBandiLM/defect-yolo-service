using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace DefectYolo.Inference.Imaging;

/// <summary>
/// The few Windows Imaging Component (WIC) calls the decoder needs, through built-in COM interop. Methods that are
/// never called are declared only to keep the vtable order (wincodec.h); calling one would be a bug.
/// </summary>
[SupportedOSPlatform("windows")]
internal static class Wic
{
    private static readonly Guid ClsidImagingFactory = new("cacaf262-9370-4615-a13b-9f5539da4c0a");

    public static readonly Guid PixelFormat8bppGray = new("6fddc324-4e03-4bfe-b185-3d77768dc908");
    public static readonly Guid PixelFormat16bppGray = new("6fddc324-4e03-4bfe-b185-3d77768dc90b");
    public static readonly Guid PixelFormat32bppBGRA = new("6fddc324-4e03-4bfe-b185-3d77768dc90f");

    public const int DecodeMetadataCacheOnDemand = 0;
    public const int BitmapDitherTypeNone = 0;
    public const int BitmapPaletteTypeCustom = 0;

    public static IWICImagingFactory CreateFactory()
    {
        var type = Type.GetTypeFromCLSID(ClsidImagingFactory, throwOnError: true);
        return (IWICImagingFactory)Activator.CreateInstance(type);
    }

    public static void Check(int hr, string what)
    {
        if (hr < 0) throw new InvalidDataException(what + " failed (HRESULT 0x" + hr.ToString("X8") + ").");
    }

    public static void Release(object comObject)
    {
        if (comObject != null && Marshal.IsComObject(comObject)) Marshal.ReleaseComObject(comObject);
    }

    [ComImport, Guid("ec5ec8a9-c395-4314-9c77-54d7a935ff70"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IWICImagingFactory
    {
        void CreateDecoderFromFilename_NotUsed();
        [PreserveSig] int CreateDecoderFromStream(IWICStream stream, IntPtr vendor, int metadataOptions, out IWICBitmapDecoder decoder);
        void CreateDecoderFromFileHandle_NotUsed();
        void CreateComponentInfo_NotUsed();
        void CreateDecoder_NotUsed();
        void CreateEncoder_NotUsed();
        void CreatePalette_NotUsed();
        [PreserveSig] int CreateFormatConverter(out IWICFormatConverter converter);
        void CreateBitmapScaler_NotUsed();
        void CreateBitmapClipper_NotUsed();
        void CreateBitmapFlipRotator_NotUsed();
        [PreserveSig] int CreateStream(out IWICStream stream);
    }

    [ComImport, Guid("135ff860-22b7-4ddf-b0f6-218f4f299a43"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IWICStream
    {
        // ISequentialStream
        void Read_NotUsed();
        void Write_NotUsed();
        // IStream
        void Seek_NotUsed();
        void SetSize_NotUsed();
        void CopyTo_NotUsed();
        void Commit_NotUsed();
        void Revert_NotUsed();
        void LockRegion_NotUsed();
        void UnlockRegion_NotUsed();
        void Stat_NotUsed();
        void Clone_NotUsed();
        // IWICStream
        void InitializeFromIStream_NotUsed();
        void InitializeFromFilename_NotUsed();
        [PreserveSig] int InitializeFromMemory(IntPtr buffer, int size);
    }

    [ComImport, Guid("9edde9e7-8dee-47ea-99df-e6faf2ed44bf"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IWICBitmapDecoder
    {
        void QueryCapability_NotUsed();
        void Initialize_NotUsed();
        void GetContainerFormat_NotUsed();
        void GetDecoderInfo_NotUsed();
        void CopyPalette_NotUsed();
        void GetMetadataQueryReader_NotUsed();
        void GetPreview_NotUsed();
        void GetColorContexts_NotUsed();
        void GetThumbnail_NotUsed();
        [PreserveSig] int GetFrameCount(out int count);
        [PreserveSig] int GetFrame(int index, out IWICBitmapFrameDecode frame);
    }

    [ComImport, Guid("3b16811b-6a43-4ec9-a813-3d930c13b940"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IWICBitmapFrameDecode
    {
        // IWICBitmapSource
        [PreserveSig] int GetSize(out int width, out int height);
        [PreserveSig] int GetPixelFormat(out Guid format);
        void GetResolution_NotUsed();
        void CopyPalette_NotUsed();
        [PreserveSig] int CopyPixels(IntPtr rect, int stride, int bufferSize, IntPtr buffer);
    }

    [ComImport, Guid("00000301-a8f2-4877-ba0a-fd2b6645fb94"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    internal interface IWICFormatConverter
    {
        // IWICBitmapSource
        [PreserveSig] int GetSize(out int width, out int height);
        [PreserveSig] int GetPixelFormat(out Guid format);
        void GetResolution_NotUsed();
        void CopyPalette_NotUsed();
        [PreserveSig] int CopyPixels(IntPtr rect, int stride, int bufferSize, IntPtr buffer);
        // IWICFormatConverter
        [PreserveSig] int Initialize(IWICBitmapFrameDecode source, ref Guid destinationFormat, int dither, IntPtr palette, double alphaThresholdPercent, int paletteTranslate);
    }
}
