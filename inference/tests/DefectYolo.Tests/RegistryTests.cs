using System.IO.Compression;
using System.Text;
using System.Text.Json;
using DefectYolo.Inference;
using DefectYolo.Inference.Api;
using DefectYolo.Inference.Registry;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;

namespace DefectYolo.Tests
{
    public class ModelNameTests
    {
        [Theory]
        [InlineData("line3-coating")]
        [InlineData("Line 3 coating")]
        [InlineData("a")]
        [InlineData("model_v1.2")]
        [InlineData("console")]
        public void Good_names_are_accepted(string name) => Assert.Null(ModelNames.Problem(name));

        [Theory]
        [InlineData("")]
        [InlineData("..")]
        [InlineData(".")]
        [InlineData("a..b")]
        [InlineData("../x")]
        [InlineData("a/b")]
        [InlineData("a\\b")]
        [InlineData("C:")]
        [InlineData(".hidden")]
        [InlineData(" lead")]
        [InlineData("trail.")]
        [InlineData("trail ")]
        [InlineData("con")]
        [InlineData("NUL.txt")]
        [InlineData("com1")]
        [InlineData("bad|name")]
        [InlineData("tab\tname")]
        [InlineData("x%2Fy")]
        public void Bad_names_are_refused(string name) => Assert.NotNull(ModelNames.Problem(name));

        [Fact]
        public void A_name_longer_than_64_characters_is_refused()
        {
            Assert.Null(ModelNames.Problem(new string('a', 64)));
            Assert.NotNull(ModelNames.Problem(new string('a', 65)));
        }
    }

    public class SafeZipTests : IDisposable
    {
        private readonly TempDir _temp = new();

        public void Dispose() => _temp.Dispose();

        [Theory]
        [InlineData("../evil.txt")]
        [InlineData("check/../../evil.txt")]
        [InlineData("..\\evil.txt")]
        [InlineData("/abs.txt")]
        [InlineData("\\abs.txt")]
        [InlineData("C:/evil.txt")]
        [InlineData("C:evil.txt")]
        [InlineData("file.txt:stream")]
        [InlineData("a//b.txt")]
        [InlineData("./a.txt")]
        [InlineData("con.txt")]
        [InlineData("check/nul")]
        [InlineData("dots..txt")]
        [InlineData("trailing./x.txt")]
        public void Unsafe_entries_are_refused_and_nothing_is_written(string entry)
        {
            string target = _temp.Sub("target");
            var zip = PackageBuilder.Zip(("manifest.json", new byte[] { 1 }), (entry, Encoding.UTF8.GetBytes("evil")));
            var ex = Assert.Throws<ApiException>(() => SafeZip.Extract(new MemoryStream(zip), target, 1 << 20, 100));
            Assert.Equal("unsafe_path", ex.Code);
            Assert.Equal(400, ex.Status);
            Assert.Empty(Directory.GetFileSystemEntries(target));
            Assert.Equal(new[] { target }, Directory.GetFileSystemEntries(_temp.Path));
        }

        [Fact]
        public void Duplicate_names_ignoring_case_are_refused()
        {
            var zip = PackageBuilder.Zip(("check/a.png", new byte[] { 1 }), ("CHECK/A.png", new byte[] { 2 }));
            Assert.Equal("unsafe_path", Assert.Throws<ApiException>(() => SafeZip.Extract(new MemoryStream(zip), _temp.Sub("t"), 1 << 20, 100)).Code);
        }

        [Fact]
        public void Good_entries_unpack_into_the_target_folder()
        {
            string target = _temp.Sub("target");
            var zip = PackageBuilder.Zip(("manifest.json", new byte[] { 1 }), ("check/0007.png", new byte[] { 2, 3 }), ("check/", Array.Empty<byte>()));
            SafeZip.Extract(new MemoryStream(zip), target, 1 << 20, 100);
            Assert.Equal(new byte[] { 2, 3 }, File.ReadAllBytes(Path.Combine(target, "check", "0007.png")));
        }

        [Fact]
        public void Size_entry_count_and_format_limits_hold()
        {
            var big = PackageBuilder.Zip(("a.bin", new byte[5000]));
            Assert.Equal("too_large", Assert.Throws<ApiException>(() => SafeZip.Extract(new MemoryStream(big), _temp.Sub("t1"), 4096, 100)).Code);
            var many = PackageBuilder.Zip(("a", new byte[1]), ("b", new byte[1]), ("c", new byte[1]));
            Assert.Equal("bad_package", Assert.Throws<ApiException>(() => SafeZip.Extract(new MemoryStream(many), _temp.Sub("t2"), 4096, 2)).Code);
            Assert.Equal("bad_package", Assert.Throws<ApiException>(() => SafeZip.Extract(new MemoryStream(new byte[] { 1, 2, 3 }), _temp.Sub("t3"), 4096, 2)).Code);
        }
    }

    /// <summary>The registry without HTTP: import and check, versions, activation, rollback, deletion, restart.</summary>
    public class RegistryTests : IDisposable
    {
        private readonly TempDir _temp = new();

        public void Dispose() => _temp.Dispose();

        private ModelRegistry NewRegistry(int maxCached = 2) =>
            new(Options.Create(new InferenceOptions { DataRoot = _temp.Path, MaxCachedTestVersions = maxCached }), NullLogger<ModelRegistry>.Instance);

        private static Task<ImportRecord> Import(ModelRegistry r, string model, byte[] zip) =>
            r.ImportAsync(model, new MemoryStream(zip), "test", CancellationToken.None);

        [Fact]
        public async Task A_faithful_classify_package_is_verified_and_stored()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Classify(8);
            var rec = await Import(r, "line3", b.BuildZip());

            Assert.True(rec.Verified, rec.Reason);
            Assert.Null(rec.Reason);
            Assert.Equal(1, rec.Version);
            Assert.Equal("classify", rec.Task);
            Assert.Equal(Assets.ClassifyClasses, rec.ClassNames);
            Assert.Equal(8, rec.Check.Items);
            Assert.Equal(8, rec.Check.Agree);
            Assert.Empty(rec.Check.Failures);
            Assert.True(rec.Check.Worst.Confidence < 1e-9);
            Assert.True(rec.Check.Verifiable);

            string dir = Path.Combine(_temp.Path, "registry", "line3", "1");
            foreach (var f in new[] { "manifest.json", "model.onnx", "report.json", "check.json", "import.json", Path.Combine("check", "c00.png") })
                Assert.True(File.Exists(Path.Combine(dir, f)), f);
            Assert.True(JsonFiles.Read<ImportRecord>(Path.Combine(dir, "import.json")).Verified);
            Assert.Empty(Directory.GetFileSystemEntries(Path.Combine(_temp.Path, "tmp")));
        }

        [Fact]
        public async Task A_faithful_detect_package_is_verified()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Detect();
            var check = b.MakeCheck();
            Assert.Contains(check.Items, i => i.Regions.Count > 0);
            Assert.Contains(check.Items, i => i.Regions.Count == 0);
            var rec = await Import(r, "boxes", b.BuildZip());
            Assert.True(rec.Verified, rec.Reason);
            Assert.Equal(4, rec.Check.Agree);
            Assert.Equal(0, rec.Check.Worst.BoxCorner);
        }

        [Fact]
        public async Task A_confidence_off_by_more_than_0_001_fails_the_check_and_blocks_activation()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Classify(6);
            b.EditCheck = c => c.Items[2].Confidence -= 0.0015;
            var rec = await Import(r, "m", b.BuildZip());
            Assert.False(rec.Verified);
            Assert.Equal(5, rec.Check.Agree);
            var f = Assert.Single(rec.Check.Failures);
            Assert.Equal("c02", f.Id);
            Assert.Equal("check/c02.png", f.File);
            Assert.Contains("confidence", f.Reason);
            Assert.NotNull(f.Expected.Confidence);
            Assert.NotNull(f.Actual.Confidence);
            Assert.InRange(rec.Check.Worst.Confidence, 0.0014, 0.0016);
            Assert.Contains("1 of 6", rec.Reason);

            var ex = await Assert.ThrowsAsync<ApiException>(() => r.ActivateAsync("m", 1, "tester", CancellationToken.None));
            Assert.Equal((409, "not_verified"), (ex.Status, ex.Code));
        }

        [Fact]
        public async Task A_difference_within_tolerance_still_agrees()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Classify(4);
            b.EditCheck = c => c.Items[1].Confidence += 0.0009;
            var rec = await Import(r, "m", b.BuildZip());
            Assert.True(rec.Verified, rec.Reason);
            Assert.InRange(rec.Check.Worst.Confidence, 0.00089, 0.00091);
        }

        [Fact]
        public async Task A_different_class_or_box_or_region_count_fails()
        {
            using var r = NewRegistry();
            var cls = PackageBuilder.Classify(3);
            cls.EditCheck = c => c.Items[0].Predicted = "Bright";
            var rec = await Import(r, "m", cls.BuildZip());
            Assert.False(rec.Verified);
            Assert.Contains("predicted", rec.Check.Failures.Single().Reason);

            var box = PackageBuilder.Detect();
            box.EditCheck = c => c.Items.First(i => i.Regions.Count > 0).Regions[0].Box[2] += 1.5;
            rec = await Import(r, "d", box.BuildZip());
            Assert.False(rec.Verified);
            Assert.Contains("box differs", rec.Check.Failures.Single().Reason);
            Assert.Equal(1.5, rec.Check.Worst.BoxCorner, 6);

            var count = PackageBuilder.Detect();
            count.EditCheck = c => c.Items.First(i => i.Regions.Count == 0).Regions.Add(new RegionDto { Class = "Dark", Score = 0.9, Box = new double[] { 0, 0, 1, 1 } });
            rec = await Import(r, "d", count.BuildZip());
            Assert.False(rec.Verified);
            Assert.Contains("region(s) found", rec.Check.Failures.Single().Reason);
            Assert.Equal(2, rec.Version);
        }

        [Fact]
        public async Task A_detect_item_whose_confidence_or_scores_disagree_fails()
        {
            using var r = NewRegistry();
            var conf = PackageBuilder.Detect();
            conf.EditCheck = c => c.Items.First(i => i.Regions.Count > 0).Confidence += 0.002;
            var rec = await Import(r, "d", conf.BuildZip());
            Assert.False(rec.Verified);
            Assert.Contains("confidence", rec.Check.Failures.Single().Reason);
            Assert.Equal(0.002, rec.Check.Worst.Confidence, 6);

            var scores = PackageBuilder.Detect();
            scores.EditCheck = c => c.Items.First(i => i.Regions.Count > 0).Scores[1] += 0.0015;
            rec = await Import(r, "d", scores.BuildZip());
            Assert.False(rec.Verified);
            Assert.Contains("score", rec.Check.Failures.Single().Reason);

            var fine = PackageBuilder.Detect();
            fine.EditCheck = c => c.Items.First(i => i.Regions.Count > 0).Confidence += 0.0009;
            rec = await Import(r, "d", fine.BuildZip());
            Assert.True(rec.Verified, rec.Reason);
        }

        [Fact]
        public async Task A_package_without_check_json_is_kept_but_not_verifiable()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Classify(2);
            b.IncludeCheck = false;
            var rec = await Import(r, "m", b.BuildZip());
            Assert.False(rec.Verified);
            Assert.False(rec.Check.Verifiable);
            Assert.StartsWith("Not verifiable: the package has no check.json", rec.Reason);
            Assert.Contains(rec.Reason, rec.Check.Problems);
            Assert.True(Directory.Exists(Path.Combine(_temp.Path, "registry", "m", "1")));
            // It loads, so it can still be tried with ?version=1.
            var outcome = await r.PredictAsync("m", 1, Images.Uniform(10, 10, 200), CancellationToken.None);
            Assert.Equal("Bright", outcome.Result.PredictedClass);
        }

        [Fact]
        public async Task Empty_check_wrong_format_and_check_for_another_model_are_not_verified()
        {
            using var r = NewRegistry();
            var empty = PackageBuilder.Classify(2);
            empty.EditCheck = c => c.Items.Clear();
            Assert.StartsWith("Not verifiable: check.json has no items", (await Import(r, "m", empty.BuildZip())).Reason);

            var format = PackageBuilder.Classify(2);
            format.EditCheck = c => c.Format = "something-else";
            Assert.Contains("format", (await Import(r, "m", format.BuildZip())).Reason);

            var other = PackageBuilder.Classify(2);
            other.EditCheck = c => c.OnnxSha256 = new string('a', 64);
            Assert.Contains("another model", (await Import(r, "m", other.BuildZip())).Reason);
        }

        [Fact]
        public async Task A_model_file_that_differs_from_the_manifest_checksum_is_not_verified()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Classify(2);
            b.OnnxOverride = File.ReadAllBytes(Assets.DetectOnnx);
            var rec = await Import(r, "m", b.BuildZip());
            Assert.False(rec.Verified);
            Assert.Contains("SHA-256", rec.Reason);
            Assert.Equal(0, rec.Check.Items);
            await Assert.ThrowsAsync<ApiException>(() => r.ActivateAsync("m", 1, null, CancellationToken.None));
        }

        [Fact]
        public async Task A_check_item_pointing_outside_the_package_fails_that_item_only()
        {
            using var r = NewRegistry();
            var b = PackageBuilder.Classify(3);
            b.EditCheck = c => c.Items[1].File = "../../manifest.json";
            var rec = await Import(r, "m", b.BuildZip());
            Assert.False(rec.Verified);
            var f = Assert.Single(rec.Check.Failures);
            Assert.Equal("c01", f.Id);
            Assert.Contains("not a relative path inside the package", f.Reason);
            Assert.Equal(2, rec.Check.Agree);
        }

        [Fact]
        public async Task Broken_packages_are_refused_without_creating_anything()
        {
            using var r = NewRegistry();
            var noManifest = PackageBuilder.Zip(("model.onnx", File.ReadAllBytes(Assets.ClassifyOnnx)));
            Assert.Equal("bad_package", (await Assert.ThrowsAsync<ApiException>(() => Import(r, "m", noManifest))).Code);
            Assert.Equal("bad_package", (await Assert.ThrowsAsync<ApiException>(() => Import(r, "m", Encoding.UTF8.GetBytes("not a zip")))).Code);
            var badJson = PackageBuilder.Zip(("manifest.json", Encoding.UTF8.GetBytes("{ nope")));
            Assert.Equal("bad_package", (await Assert.ThrowsAsync<ApiException>(() => Import(r, "m", badJson))).Code);
            var b = PackageBuilder.Classify(2);
            b.Extra["../escape.txt"] = new byte[] { 1 };
            Assert.Equal("unsafe_path", (await Assert.ThrowsAsync<ApiException>(() => Import(r, "m", b.BuildZip()))).Code);
            Assert.Equal("invalid_model_name", (await Assert.ThrowsAsync<ApiException>(() => Import(r, "../m", PackageBuilder.Classify(1).BuildZip()))).Code);

            Assert.False(Directory.Exists(Path.Combine(_temp.Path, "registry", "m")));
            Assert.False(File.Exists(Path.Combine(_temp.Path, "escape.txt")));
            Assert.Empty(Directory.GetFileSystemEntries(Path.Combine(_temp.Path, "tmp")));
            Assert.Equal(0, r.ModelCount);
        }

        [Fact]
        public async Task Versions_count_up_and_are_never_reused()
        {
            using var r = NewRegistry();
            var zip = PackageBuilder.Classify(2).BuildZip();
            Assert.Equal(1, (await Import(r, "m", zip)).Version);
            Assert.Equal(2, (await Import(r, "m", zip)).Version);
            Assert.Equal(3, (await Import(r, "m", zip)).Version);
            await r.DeleteVersionAsync("m", 3, CancellationToken.None);
            Assert.Equal(4, (await Import(r, "m", zip)).Version);
            Assert.Equal(new[] { 1, 2, 4 }, r.Detail("m").Versions.Select(v => v.Version));
            Assert.Equal(1, (await Import(r, "other", zip)).Version);
            Assert.Equal(3, r.List().Single(m => m.Model == "m").Versions);
        }

        [Fact]
        public async Task Activate_roll_back_deactivate_and_the_history()
        {
            using var r = NewRegistry();
            var zip = PackageBuilder.Classify(2).BuildZip();
            await Import(r, "m", zip);
            await Import(r, "m", zip);

            var a1 = await r.ActivateAsync("m", 1, "admin@PC1", CancellationToken.None);
            Assert.Equal((1, (int?)null), (a1.Active.Version, a1.Previous));
            Assert.Equal(1, (await r.PredictAsync("m", null, Images.Uniform(8, 8, 100), CancellationToken.None)).Version);
            var a2 = await r.ActivateAsync("m", 2, "admin@PC1", CancellationToken.None);
            Assert.Equal((2, (int?)1), (a2.Active.Version, a2.Previous));
            Assert.Equal(2, (await r.PredictAsync("m", null, Images.Uniform(8, 8, 100), CancellationToken.None)).Version);
            var back = await r.ActivateAsync("m", 1, "qa@PC2", CancellationToken.None); // roll back
            Assert.Equal((1, (int?)2), (back.Active.Version, back.Previous));

            var active = JsonFiles.Read<ActiveRecord>(Path.Combine(_temp.Path, "registry", "m", "active.json"));
            Assert.Equal(1, active.Version);
            Assert.Equal("qa@PC2", active.By);
            Assert.Equal(new int?[] { 1, 2, 1 }, active.History.Select(h => h.Version));
            Assert.All(active.History, h => Assert.EndsWith("Z", h.ActivatedUtc));

            var detail = r.Detail("m");
            Assert.Equal(1, detail.Active.Version);
            Assert.True(detail.Versions.Single(v => v.Version == 1).Active);
            Assert.True(detail.Versions.All(v => v.Verified));
            Assert.Equal(3, detail.History.Count);
            Assert.NotNull(detail.Versions[0].Report);
            Assert.Null(detail.Versions[0].Report["test"]?["perClass"]);

            var off = await r.DeactivateAsync("m", "admin@PC1", CancellationToken.None);
            Assert.Null(off.Active);
            Assert.Equal(1, off.Previous);
            var ex = await Assert.ThrowsAsync<ApiException>(() => r.PredictAsync("m", null, Images.Uniform(8, 8, 100), CancellationToken.None));
            Assert.Equal((404, "no_active_version"), (ex.Status, ex.Code));
            active = JsonFiles.Read<ActiveRecord>(Path.Combine(_temp.Path, "registry", "m", "active.json"));
            Assert.Null(active.Version);
            Assert.Equal("deactivate", active.History.Last().Action);
        }

        [Fact]
        public async Task Conflicts_and_unknowns_give_409_and_404()
        {
            using var r = NewRegistry();
            await Import(r, "m", PackageBuilder.Classify(2).BuildZip());
            await r.ActivateAsync("m", 1, null, CancellationToken.None);

            var e1 = await Assert.ThrowsAsync<ApiException>(() => r.DeleteVersionAsync("m", 1, CancellationToken.None));
            Assert.Equal((409, "version_active"), (e1.Status, e1.Code));
            var e2 = await Assert.ThrowsAsync<ApiException>(() => r.ActivateAsync("m", 7, null, CancellationToken.None));
            Assert.Equal((404, "unknown_version"), (e2.Status, e2.Code));
            var e3 = await Assert.ThrowsAsync<ApiException>(() => r.DeleteVersionAsync("m", 7, CancellationToken.None));
            Assert.Equal((404, "unknown_version"), (e3.Status, e3.Code));
            var e4 = await Assert.ThrowsAsync<ApiException>(() => r.ActivateAsync("nobody", 1, null, CancellationToken.None));
            Assert.Equal((404, "unknown_model"), (e4.Status, e4.Code));
            var e5 = await Assert.ThrowsAsync<ApiException>(() => r.PredictAsync("m", 9, Images.Uniform(8, 8, 1), CancellationToken.None));
            Assert.Equal((404, "unknown_version"), (e5.Status, e5.Code));
            // model names are compared without regard to case, as Windows folders are
            Assert.Equal(1, (await r.PredictAsync("M", null, Images.Uniform(8, 8, 100), CancellationToken.None)).Version);
        }

        [Fact]
        public async Task The_active_version_survives_a_restart()
        {
            using (var r = NewRegistry())
            {
                await Import(r, "m", PackageBuilder.Classify(2).BuildZip());
                await Import(r, "m", PackageBuilder.Classify(2).BuildZip());
                await r.ActivateAsync("m", 2, "admin", CancellationToken.None);
            }
            using (var r = NewRegistry())
            {
                Assert.Equal(2, r.List().Single().Active);
                var outcome = await r.PredictAsync("m", null, Images.Uniform(8, 8, 220), CancellationToken.None);
                Assert.Equal((2, "Bright"), (outcome.Version, outcome.Result.PredictedClass));
                Assert.Equal(3, (await Import(r, "m", PackageBuilder.Classify(1).BuildZip())).Version);
            }
        }

        [Fact]
        public async Task An_active_version_whose_files_were_changed_reports_an_error_instead_of_answering()
        {
            using (var r = NewRegistry())
            {
                await Import(r, "m", PackageBuilder.Classify(2).BuildZip());
                await r.ActivateAsync("m", 1, "admin", CancellationToken.None);
            }
            File.WriteAllBytes(Path.Combine(_temp.Path, "registry", "m", "1", "model.onnx"), File.ReadAllBytes(Assets.DetectOnnx));
            using (var r = NewRegistry())
            {
                var ex = await Assert.ThrowsAsync<ApiException>(() => r.PredictAsync("m", null, Images.Uniform(8, 8, 220), CancellationToken.None));
                Assert.Equal((500, "active_version_unavailable"), (ex.Status, ex.Code));
                Assert.Contains("checksum", ex.Message);
                Assert.Contains("checksum", r.Detail("m").ActiveError);
            }
        }

        [Fact]
        public async Task A_retired_version_is_disposed_only_after_its_running_predictions()
        {
            using var r = NewRegistry();
            var zip = PackageBuilder.Classify(2).BuildZip();
            await Import(r, "m", zip);
            await Import(r, "m", zip);
            await r.ActivateAsync("m", 1, null, CancellationToken.None);
            var h1 = r.LoadedHandle("m", 1);
            Assert.True(h1.TryAcquire()); // a prediction in flight
            await r.ActivateAsync("m", 2, null, CancellationToken.None);
            Assert.True(h1.IsRetired);
            Assert.False(h1.IsDisposed);
            Assert.Equal("Bright", h1.Engine.Infer(Images.Uniform(8, 8, 220)).PredictedClass); // still usable
            h1.Release();
            Assert.True(h1.IsDisposed);
            Assert.False(h1.TryAcquire());
            Assert.Equal(2, (await r.PredictAsync("m", null, Images.Uniform(8, 8, 100), CancellationToken.None)).Version);
        }

        [Fact]
        public async Task Tested_versions_are_cached_up_to_the_limit()
        {
            using var r = NewRegistry(maxCached: 1);
            var zip = PackageBuilder.Classify(1).BuildZip();
            await Import(r, "m", zip);
            await Import(r, "m", zip);
            await Import(r, "m", zip);
            Assert.Null(r.LoadedHandle("m", 1)); // pushed out by later imports
            Assert.Null(r.LoadedHandle("m", 2));
            Assert.NotNull(r.LoadedHandle("m", 3));
            await r.PredictAsync("m", 1, Images.Uniform(8, 8, 100), CancellationToken.None);
            Assert.NotNull(r.LoadedHandle("m", 1));
            Assert.Null(r.LoadedHandle("m", 3));
            await r.DeleteVersionAsync("m", 1, CancellationToken.None);
            Assert.Null(r.LoadedHandle("m", 1));
            Assert.False(Directory.Exists(Path.Combine(_temp.Path, "registry", "m", "1")));
        }

        [Fact]
        public void Leftovers_of_an_interrupted_import_are_removed_at_start()
        {
            Directory.CreateDirectory(Path.Combine(_temp.Path, "tmp", "incoming-x"));
            Directory.CreateDirectory(Path.Combine(_temp.Path, "registry", "m", ".deleted-1-x"));
            Directory.CreateDirectory(Path.Combine(_temp.Path, "registry", "m", "5"));
            using var r = NewRegistry();
            Assert.Empty(Directory.GetFileSystemEntries(Path.Combine(_temp.Path, "tmp")));
            Assert.False(Directory.Exists(Path.Combine(_temp.Path, "registry", "m", ".deleted-1-x")));
            var v = Assert.Single(r.Detail("m").Versions);
            Assert.False(v.Verified);
            Assert.Contains("did not finish", v.Reason);
        }
    }
}
