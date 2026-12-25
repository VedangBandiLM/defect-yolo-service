using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using DefectYolo.Engine;
using DefectYolo.Inference;
using DefectYolo.Inference.Registry;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;

namespace DefectYolo.Tests
{
    /// <summary>The service in process, on its own temporary data root.</summary>
    public sealed class ServiceFactory : WebApplicationFactory<Program>
    {
        public TempDir Temp { get; } = new();

        protected override void ConfigureWebHost(IWebHostBuilder builder)
        {
            builder.UseEnvironment("Testing");
            builder.UseSetting("Inference:DataRoot", Temp.Path);
            builder.ConfigureServices(s => s.PostConfigure<InferenceOptions>(o =>
            {
                o.DataRoot = Temp.Path;
                o.MaxConcurrentPredictions = 8;
            }));
        }

        public ModelRegistry Registry => Services.GetRequiredService<ModelRegistry>();

        protected override void Dispose(bool disposing)
        {
            base.Dispose(disposing);
            if (disposing) Temp.Dispose();
        }
    }

    public class ApiTests : IDisposable
    {
        private static readonly string[] PredictFields =
            { "label", "predictedLabel", "score", "status", "confidence", "margin", "classes", "model", "version", "task", "regions", "tiles", "timingsMs" };

        private readonly ServiceFactory _factory = new();
        private readonly HttpClient _client;

        public ApiTests() => _client = _factory.CreateClient();

        public void Dispose()
        {
            _client.Dispose();
            _factory.Dispose();
        }

        private async Task<JsonElement> Json(HttpResponseMessage response)
        {
            var text = await response.Content.ReadAsStringAsync();
            Assert.Equal("application/json", response.Content.Headers.ContentType?.MediaType);
            return JsonDocument.Parse(text).RootElement.Clone();
        }

        private async Task<JsonElement> Import(string model, byte[] zip, HttpStatusCode expected = HttpStatusCode.OK)
        {
            var content = new ByteArrayContent(zip);
            content.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
            var response = await _client.PostAsync("/v1/models/" + Uri.EscapeDataString(model) + "/import", content);
            Assert.Equal(expected, response.StatusCode);
            return await Json(response);
        }

        private Task<HttpResponseMessage> Activate(string model, int version, string by = "admin@PC1") =>
            _client.PostAsJsonAsync("/v1/models/" + model + "/activate", new { version, by });

        private Task<HttpResponseMessage> Predict(string model, byte[] body, string contentType = "image/png", string query = "")
        {
            var content = new ByteArrayContent(body);
            content.Headers.ContentType = new MediaTypeHeaderValue(contentType);
            return _client.PostAsync("/v1/models/" + model + "/predict" + query, content);
        }

        private static byte[] Png(GrayImage image) => Encoders.PngGrey(image);

        [Fact]
        public async Task Health_info_and_models_answer()
        {
            var health = await Json(await _client.GetAsync("/v1/health"));
            Assert.True(health.GetProperty("ok").GetBoolean());
            Assert.Equal(0, health.GetProperty("models").GetInt32());

            var info = await Json(await _client.GetAsync("/v1/info"));
            Assert.Equal("defect-yolo-inference", info.GetProperty("service").GetString());
            Assert.Equal(1, info.GetProperty("protocol").GetInt32());
            Assert.Equal("CPU", info.GetProperty("executionProvider").GetString());
            Assert.StartsWith("1.", info.GetProperty("onnxRuntime").GetString());

            var models = await Json(await _client.GetAsync("/v1/models"));
            Assert.Equal(JsonValueKind.Array, models.ValueKind);
            Assert.Equal(0, models.GetArrayLength());
        }

        [Fact]
        public async Task Import_activate_and_predict_a_png_with_the_contract_shape()
        {
            var imported = await Import("line3-coating", PackageBuilder.Classify(6).BuildZip());
            Assert.Equal(new[] { "model", "version", "task", "classNames", "verified", "check" }, imported.EnumerateObject().Take(6).Select(p => p.Name));
            Assert.True(imported.GetProperty("verified").GetBoolean());
            Assert.Equal(1, imported.GetProperty("version").GetInt32());
            var check = imported.GetProperty("check");
            Assert.Equal(6, check.GetProperty("items").GetInt32());
            Assert.Equal(6, check.GetProperty("agree").GetInt32());
            Assert.Equal(0, check.GetProperty("failures").GetArrayLength());
            Assert.True(check.TryGetProperty("worst", out _));

            var activated = await Activate("line3-coating", 1);
            Assert.Equal(HttpStatusCode.OK, activated.StatusCode);
            Assert.Equal(1, (await Json(activated)).GetProperty("active").GetProperty("version").GetInt32());

            var response = await Predict("line3-coating", Png(Images.Uniform(60, 40, 210)));
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            var p = await Json(response);
            Assert.Equal(PredictFields, p.EnumerateObject().Select(x => x.Name));
            Assert.Equal("Bright", p.GetProperty("predictedLabel").GetString());
            var classes = p.GetProperty("classes").EnumerateArray().Select(c => c.GetString()).ToList();
            Assert.Equal(classes.IndexOf("Bright"), p.GetProperty("label").GetInt32());
            var score = p.GetProperty("score").EnumerateArray().Select(s => s.GetDouble()).ToArray();
            Assert.Equal(3, score.Length);
            Assert.Equal(1.0, score.Sum(), 5);
            Assert.Equal(score.Max(), p.GetProperty("confidence").GetDouble(), 12);
            Assert.Equal("ok", p.GetProperty("status").GetString());
            Assert.Equal("line3-coating", p.GetProperty("model").GetString());
            Assert.Equal(1, p.GetProperty("version").GetInt32());
            Assert.Equal("classify", p.GetProperty("task").GetString());
            Assert.Equal(0, p.GetProperty("regions").GetArrayLength());
            Assert.Equal(6, p.GetProperty("tiles").GetInt32()); // 60 x 40 at tile 32, overlap 8: 3 x 2 tiles
            var t = p.GetProperty("timingsMs");
            foreach (var key in new[] { "preprocess", "run", "postprocess", "total" }) Assert.True(t.GetProperty(key).GetDouble() >= 0);

            var uncertain = await Json(await Predict("line3-coating", Png(Images.Uniform(30, 30, 90))));
            Assert.Equal("uncertain", uncertain.GetProperty("status").GetString());
        }

        [Fact]
        public async Task Import_by_path_and_model_detail()
        {
            string zipPath = Path.Combine(_factory.Temp.Sub("in"), "package.zip");
            File.WriteAllBytes(zipPath, PackageBuilder.Classify(3).BuildZip());
            var response = await _client.PostAsJsonAsync("/v1/models/m/import", new { path = zipPath });
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            Assert.True((await Json(response)).GetProperty("verified").GetBoolean());

            var relative = await _client.PostAsJsonAsync("/v1/models/m/import", new { path = "package.zip" });
            Assert.Equal(HttpStatusCode.BadRequest, relative.StatusCode);
            Assert.Equal("bad_request", (await Json(relative)).GetProperty("code").GetString());

            var detail = await Json(await _client.GetAsync("/v1/models/m"));
            Assert.Equal("m", detail.GetProperty("model").GetString());
            Assert.Equal(JsonValueKind.Null, detail.GetProperty("active").ValueKind);
            var v = detail.GetProperty("versions").EnumerateArray().Single();
            Assert.True(v.GetProperty("verified").GetBoolean());
            Assert.Equal(3, v.GetProperty("check").GetProperty("items").GetInt32());
            Assert.Equal("dys-report-1", v.GetProperty("report").GetProperty("format").GetString());

            var list = await Json(await _client.GetAsync("/v1/models"));
            var entry = list.EnumerateArray().Single();
            Assert.Equal(("m", JsonValueKind.Null, 1), (entry.GetProperty("model").GetString(), entry.GetProperty("active").ValueKind, entry.GetProperty("versions").GetInt32()));

            Assert.Equal(HttpStatusCode.NotFound, (await _client.GetAsync("/v1/models/nobody")).StatusCode);
            var bad = await _client.GetAsync("/v1/models/a..b");
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
            Assert.Equal("invalid_model_name", (await Json(bad)).GetProperty("code").GetString());
        }

        [Fact]
        public async Task Raw_grey_and_bad_bodies()
        {
            await Import("m", PackageBuilder.Classify(2).BuildZip());
            await Activate("m", 1);

            var raw = Images.Uniform(20, 10, 30).Pixels;
            var ok = await Predict("m", raw, "application/octet-stream", "?width=20&height=10");
            Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
            Assert.Equal("Dark", (await Json(ok)).GetProperty("predictedLabel").GetString());

            var wrongLength = await Predict("m", raw, "application/octet-stream", "?width=21&height=10");
            Assert.Equal(HttpStatusCode.BadRequest, wrongLength.StatusCode);
            var e = await Json(wrongLength);
            Assert.Equal(("error", "bad_image"), (e.GetProperty("status").GetString(), e.GetProperty("code").GetString()));
            Assert.False(e.TryGetProperty("label", out _));

            Assert.Equal(HttpStatusCode.BadRequest, (await Predict("m", raw, "application/octet-stream")).StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, (await Predict("m", new byte[] { 1, 2, 3 }, "image/png")).StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, (await Predict("m", Array.Empty<byte>(), "image/png")).StatusCode);
            Assert.Equal(HttpStatusCode.UnsupportedMediaType, (await Predict("m", raw, "text/plain")).StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, (await Predict("m", Png(Images.Uniform(8, 8, 1)), "image/png", "?version=abc")).StatusCode);

            // a BMP sent as image/bmp, and a PNG sent as application/octet-stream without a size, are decoded by their bytes
            var bmp = Encoders.Bmp(9, 9, grey: Images.Uniform(9, 9, 220).Pixels);
            Assert.Equal("Bright", (await Json(await Predict("m", bmp, "image/bmp"))).GetProperty("predictedLabel").GetString());
            Assert.Equal("Bright", (await Json(await Predict("m", Png(Images.Uniform(9, 9, 220)), "application/octet-stream"))).GetProperty("predictedLabel").GetString());
        }

        [Fact]
        public async Task Errors_never_carry_an_earlier_answer()
        {
            var unknown = await Predict("nobody", Png(Images.Uniform(8, 8, 100)));
            Assert.Equal(HttpStatusCode.NotFound, unknown.StatusCode);
            Assert.Equal("unknown_model", (await Json(unknown)).GetProperty("code").GetString());

            await Import("m", PackageBuilder.Classify(2).BuildZip());
            var none = await Predict("m", Png(Images.Uniform(8, 8, 100)));
            Assert.Equal(HttpStatusCode.NotFound, none.StatusCode);
            var n = await Json(none);
            Assert.Equal(("error", "no_active_version"), (n.GetProperty("status").GetString(), n.GetProperty("code").GetString()));

            await Activate("m", 1);
            for (int round = 0; round < 3; round++)
            {
                var good = await Predict("m", Png(Images.Uniform(16, 16, 220)));
                Assert.Equal(HttpStatusCode.OK, good.StatusCode);
                Assert.Equal("Bright", (await Json(good)).GetProperty("predictedLabel").GetString());

                // An all-black image makes the synthetic model return NaN: the engine fails.
                var failed = await Predict("m", Png(Images.Uniform(16, 16, 0)));
                Assert.Equal(HttpStatusCode.InternalServerError, failed.StatusCode);
                var f = await Json(failed);
                Assert.Equal(new[] { "status", "error", "code" }, f.EnumerateObject().Select(x => x.Name));
                Assert.Equal("error", f.GetProperty("status").GetString());
                Assert.Contains("NaN", f.GetProperty("error").GetString());
            }
        }

        [Fact]
        public async Task A_version_can_be_tried_before_activation_even_when_unverified()
        {
            var b = PackageBuilder.Classify(3);
            b.EditCheck = c => c.Items[0].Confidence = 0.1;
            var imported = await Import("m", b.BuildZip());
            Assert.False(imported.GetProperty("verified").GetBoolean());
            Assert.Equal(1, imported.GetProperty("check").GetProperty("failures").GetArrayLength());
            Assert.NotNull(imported.GetProperty("reason").GetString());

            var tried = await Predict("m", Png(Images.Uniform(16, 16, 128)), query: "?version=1");
            Assert.Equal(HttpStatusCode.OK, tried.StatusCode);
            Assert.Equal(1, (await Json(tried)).GetProperty("version").GetInt32());
            Assert.Equal(HttpStatusCode.NotFound, (await Predict("m", Png(Images.Uniform(16, 16, 128)), query: "?version=9")).StatusCode);

            var refused = await Activate("m", 1);
            Assert.Equal(HttpStatusCode.Conflict, refused.StatusCode);
            Assert.Equal("not_verified", (await Json(refused)).GetProperty("code").GetString());

            var noBody = await _client.PostAsync("/v1/models/m/activate", new StringContent("", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.BadRequest, noBody.StatusCode);
            var badJson = await _client.PostAsync("/v1/models/m/activate", new StringContent("{ version: ", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.BadRequest, badJson.StatusCode);
        }

        [Fact]
        public async Task Delete_and_deactivate_over_http()
        {
            var zip = PackageBuilder.Classify(2).BuildZip();
            await Import("m", zip);
            await Import("m", zip);
            await Activate("m", 2);

            var active = await _client.DeleteAsync("/v1/models/m/versions/2");
            Assert.Equal(HttpStatusCode.Conflict, active.StatusCode);
            Assert.Equal("version_active", (await Json(active)).GetProperty("code").GetString());
            Assert.Equal(HttpStatusCode.OK, (await _client.DeleteAsync("/v1/models/m/versions/1")).StatusCode);
            Assert.Equal(HttpStatusCode.NotFound, (await _client.DeleteAsync("/v1/models/m/versions/1")).StatusCode);
            Assert.Equal(HttpStatusCode.BadRequest, (await _client.DeleteAsync("/v1/models/m/versions/x")).StatusCode);

            var off = await _client.PostAsync("/v1/models/m/deactivate", null);
            Assert.Equal(HttpStatusCode.OK, off.StatusCode);
            var o = await Json(off);
            Assert.Equal(JsonValueKind.Null, o.GetProperty("active").ValueKind);
            Assert.Equal(2, o.GetProperty("previous").GetInt32());
            Assert.Equal(HttpStatusCode.NotFound, (await Predict("m", Png(Images.Uniform(8, 8, 100)))).StatusCode);
            Assert.Equal(HttpStatusCode.OK, (await _client.DeleteAsync("/v1/models/m/versions/2")).StatusCode);
        }

        [Fact]
        public async Task Detect_answers_regions_and_nothing_found()
        {
            await Import("boxes", PackageBuilder.Detect().BuildZip());
            await Activate("boxes", 1);

            var found = await Json(await Predict("boxes", Png(Images.Spot(64, 64, 128, 20, 36, 26, 42, 0))));
            Assert.Equal(PredictFields, found.EnumerateObject().Select(x => x.Name));
            Assert.Equal(("Dark", 0, "ok", "detect"), (found.GetProperty("predictedLabel").GetString(), found.GetProperty("label").GetInt32(),
                found.GetProperty("status").GetString(), found.GetProperty("task").GetString()));
            var region = found.GetProperty("regions").EnumerateArray().Single();
            Assert.Equal("Dark", region.GetProperty("class").GetString());
            Assert.Equal(new double[] { 16, 32, 32, 48 }, region.GetProperty("box").EnumerateArray().Select(x => x.GetDouble()));
            var score = found.GetProperty("score").EnumerateArray().Select(x => x.GetDouble()).ToArray();
            Assert.Equal(region.GetProperty("score").GetDouble(), score[0], 12);
            Assert.Equal(0, score[1]);

            var nothing = await Json(await Predict("boxes", Png(Images.Uniform(64, 64, 128))));
            Assert.Equal(("nothing_found", "", -1), (nothing.GetProperty("status").GetString(), nothing.GetProperty("predictedLabel").GetString(), nothing.GetProperty("label").GetInt32()));
            Assert.All(nothing.GetProperty("score").EnumerateArray(), s => Assert.Equal(0, s.GetDouble()));
            Assert.Equal(0, nothing.GetProperty("regions").GetArrayLength());
        }

        [Fact]
        public async Task Unsafe_or_broken_packages_get_400_and_leave_nothing()
        {
            var b = PackageBuilder.Classify(1);
            b.Extra["..\\..\\evil.txt"] = new byte[] { 1 };
            var e = await Import("m", b.BuildZip(), HttpStatusCode.BadRequest);
            Assert.Equal("unsafe_path", e.GetProperty("code").GetString());
            Assert.Contains("evil.txt", e.GetProperty("error").GetString());
            var notZip = await Import("m", Encoding.UTF8.GetBytes("hello"), HttpStatusCode.BadRequest);
            Assert.Equal("bad_package", notZip.GetProperty("code").GetString());
            var badName = await Import("con", PackageBuilder.Classify(1).BuildZip(), HttpStatusCode.BadRequest);
            Assert.Equal("invalid_model_name", badName.GetProperty("code").GetString());
            Assert.Equal(0, (await Json(await _client.GetAsync("/v1/models"))).GetArrayLength());
        }

        [Fact]
        public async Task Parallel_predictions_during_activation_swaps_all_succeed()
        {
            var zip = PackageBuilder.Classify(2).BuildZip();
            await Import("m", zip);
            await Import("m", zip);
            Assert.Equal(HttpStatusCode.OK, (await Activate("m", 1)).StatusCode);

            var registry = _factory.Registry;
            var png = Png(Images.Uniform(48, 40, 210));
            var versions = new ConcurrentBag<int>();
            var failures = new ConcurrentBag<string>();
            int done = 0;
            using var stop = new CancellationTokenSource();
            var workers = Enumerable.Range(0, 8).Select(_ => Task.Run(async () =>
            {
                while (!stop.IsCancellationRequested)
                {
                    var response = await Predict("m", png);
                    string text = await response.Content.ReadAsStringAsync();
                    if (response.StatusCode != HttpStatusCode.OK) { failures.Add((int)response.StatusCode + " " + text); continue; }
                    var p = JsonDocument.Parse(text).RootElement;
                    if (p.GetProperty("predictedLabel").GetString() != "Bright") failures.Add(text);
                    versions.Add(p.GetProperty("version").GetInt32());
                    Interlocked.Increment(ref done);
                }
            })).ToArray();

            var handles = new List<VersionHandle>();
            for (int i = 0; i < 20; i++)
            {
                int v = i % 2 == 0 ? 2 : 1;
                var r = await Activate("m", v, "swap-" + i);
                Assert.Equal(HttpStatusCode.OK, r.StatusCode);
                handles.Add(registry.LoadedHandle("m", v));
                await Task.Delay(15);
            }
            stop.Cancel();
            await Task.WhenAll(workers);

            Assert.Empty(failures);
            Assert.True(done > 40, "only " + done + " predictions ran");
            Assert.Contains(1, versions);
            Assert.Contains(2, versions);
            var last = handles[^1];
            Assert.Equal(1, last.Version);
            Assert.False(last.IsDisposed);
            Assert.All(handles.Take(handles.Count - 1), h => Assert.True(h.IsDisposed, "a replaced version was not disposed"));
            Assert.Equal(1, (await Json(await Predict("m", png))).GetProperty("version").GetInt32());

            var history = JsonFiles.Read<ActiveRecord>(Path.Combine(_factory.Temp.Path, "registry", "m", "active.json")).History;
            Assert.Equal(21, history.Count);
        }
    }
}
