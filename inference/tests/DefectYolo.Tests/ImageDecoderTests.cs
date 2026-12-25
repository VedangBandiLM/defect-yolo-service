using DefectYolo.Inference.Imaging;

namespace DefectYolo.Tests
{
    public class ImageDecoderTests
    {
        private static byte Luma(int r, int g, int b) => (byte)((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);

        [Fact]
        public void Grey_png_round_trips_exactly()
        {
            var src = Images.Noise(37, 23, 5);
            var img = ImageDecoder.Decode(Encoders.PngGrey(src));
            Assert.Equal((37, 23), (img.Width, img.Height));
            Assert.Equal(src.Pixels, img.Pixels);
        }

        [Fact]
        public void Colour_png_uses_bt601_and_ignores_alpha()
        {
            var rng = new Random(7);
            int w = 13, h = 9;
            var rgb = new byte[w * h * 3];
            rng.NextBytes(rgb);
            var expected = new byte[w * h];
            for (int i = 0; i < expected.Length; i++) expected[i] = Luma(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
            Assert.Equal(expected, ImageDecoder.Decode(Encoders.Png(w, h, 2, 8, rgb)).Pixels);

            var rgba = new byte[w * h * 4];
            for (int i = 0; i < w * h; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = (byte)(i * 7); }
            Assert.Equal(expected, ImageDecoder.Decode(Encoders.Png(w, h, 6, 8, rgba)).Pixels);
        }

        [Fact]
        public void Equal_channels_keep_their_value()
        {
            var rgb = new byte[256 * 3];
            for (int v = 0; v < 256; v++) rgb[3 * v] = rgb[3 * v + 1] = rgb[3 * v + 2] = (byte)v;
            var img = ImageDecoder.Decode(Encoders.Png(256, 1, 2, 8, rgb));
            Assert.Equal(Enumerable.Range(0, 256).Select(v => (byte)v), img.Pixels);
        }

        [Fact]
        public void Sixteen_bit_grey_keeps_the_high_byte()
        {
            int w = 5, h = 2;
            var raw = new byte[w * h * 2];
            var expected = new byte[w * h];
            for (int i = 0; i < w * h; i++)
            {
                int v = i * 6553 + 255;
                raw[2 * i] = (byte)(v >> 8); raw[2 * i + 1] = (byte)v; // PNG is big-endian
                expected[i] = (byte)(v >> 8);
            }
            Assert.Equal(expected, ImageDecoder.Decode(Encoders.Png(w, h, 0, 16, raw)).Pixels);
        }

        [Fact]
        public void Palette_png_is_converted_through_its_colours()
        {
            var palette = new byte[] { 0, 0, 0, 255, 0, 0, 10, 200, 30 };
            var idx = new byte[] { 0, 1, 2, 2, 1, 0 };
            var img = ImageDecoder.Decode(Encoders.Png(3, 2, 3, 8, idx, palette));
            Assert.Equal(new[] { Luma(0, 0, 0), Luma(255, 0, 0), Luma(10, 200, 30), Luma(10, 200, 30), Luma(255, 0, 0), Luma(0, 0, 0) }, img.Pixels);
        }

        [Fact]
        public void Bmp_24_bit_and_8_bit_grey_are_exact()
        {
            int w = 7, h = 5; // 7 * 3 = 21 bytes per row: tests the row padding
            var bgr = new byte[w * h * 3];
            new Random(3).NextBytes(bgr);
            var expected = new byte[w * h];
            for (int i = 0; i < expected.Length; i++) expected[i] = Luma(bgr[3 * i + 2], bgr[3 * i + 1], bgr[3 * i]);
            Assert.Equal(expected, ImageDecoder.Decode(Encoders.Bmp(w, h, bgr: bgr)).Pixels);

            var grey = Images.Noise(w, h, 9).Pixels;
            Assert.Equal(grey, ImageDecoder.Decode(Encoders.Bmp(w, h, grey: grey)).Pixels);
        }

        [Fact]
        public void Jpeg_grey_and_colour_decode_close_to_their_source()
        {
            var g = ImageDecoder.Decode(File.ReadAllBytes(Path.Combine(Assets.Dir, "gradient.jpg")));
            Assert.Equal((32, 16), (g.Width, g.Height));
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 32; x++)
                    Assert.InRange(g[x, y], Math.Max(0, x * 8 - 4), Math.Min(255, x * 8 + 4));

            var c = ImageDecoder.Decode(File.ReadAllBytes(Path.Combine(Assets.Dir, "colour.jpg")));
            Assert.Equal((16, 16), (c.Width, c.Height));
            int expected = Luma(200, 100, 50);
            Assert.All(c.Pixels, p => Assert.InRange(p, expected - 3, expected + 3));
        }

        [Fact]
        public void Broken_or_unknown_bytes_are_refused()
        {
            Assert.Throws<InvalidDataException>(() => ImageDecoder.Decode(new byte[] { 1, 2, 3, 4 }));
            Assert.Throws<InvalidDataException>(() => ImageDecoder.Decode(Array.Empty<byte>()));
            Assert.Throws<InvalidDataException>(() => ImageDecoder.Decode(System.Text.Encoding.ASCII.GetBytes("GIF89a......")));
            var png = Encoders.PngGrey(Images.Noise(20, 20, 1));
            Assert.Throws<InvalidDataException>(() => ImageDecoder.Decode(png.Take(40).ToArray()));
            var jpeg = File.ReadAllBytes(Path.Combine(Assets.Dir, "gradient.jpg"));
            Assert.Throws<InvalidDataException>(() => ImageDecoder.Decode(jpeg.Take(30).ToArray()));
        }

        [Fact]
        public void Pixel_limit_and_raw_size_are_enforced()
        {
            var png = Encoders.PngGrey(Images.Noise(20, 20, 1));
            Assert.Throws<InvalidDataException>(() => ImageDecoder.Decode(png, maxPixels: 399));
            Assert.Equal(400, ImageDecoder.Decode(png, maxPixels: 400).Pixels.Length);
            Assert.Equal(new byte[] { 1, 2, 3, 4, 5, 6 }, ImageDecoder.FromRaw(new byte[] { 1, 2, 3, 4, 5, 6 }, 3, 2).Pixels);
            Assert.Throws<InvalidDataException>(() => ImageDecoder.FromRaw(new byte[5], 3, 2));
            Assert.Throws<InvalidDataException>(() => ImageDecoder.FromRaw(new byte[6], 0, 2));
        }

        [Fact]
        public void Decoding_in_parallel_gives_the_same_pixels()
        {
            var src = Images.Noise(64, 48, 11);
            var png = Encoders.PngGrey(src);
            Parallel.For(0, 64, new ParallelOptions { MaxDegreeOfParallelism = 8 }, _ => Assert.Equal(src.Pixels, ImageDecoder.Decode(png).Pixels));
        }
    }
}
