"""The offline bundle: built from a commit, byte-for-byte reproducible, refuses uncommitted work and personal paths,
and carries wheels, weights, a Python installer and an inference build only when they check out."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path

from .helpers import TRAINER_DIR, remove, temp_dir

sys.path.insert(0, str(TRAINER_DIR / "tools"))
import build_bundle  # noqa: E402

GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
           "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
WEIGHT_BYTES = b"stand-in weights"
PYTHON_BYTES = b"stand-in python installer"


def git(repo: Path, *args: str, date: str = "2026-01-02T03:04:06Z") -> str:
    env = {**GIT_ENV, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise AssertionError(f"git {args}: {proc.stderr}")
    return proc.stdout.strip()


def quiet(*_):
    pass


def fake_wheel(folder: Path, dist: str, version: str, tag: str = "py3-none-any", licence: str = "MIT") -> Path:
    buffer = io.BytesIO()
    norm = dist.replace("-", "_")
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(f"{norm}/__init__.py", "")
        zf.writestr(f"{norm}-{version}.dist-info/METADATA",
                    f"Metadata-Version: 2.4\nName: {dist}\nVersion: {version}\nLicense-Expression: {licence}\n")
        zf.writestr(f"{norm}-{version}.dist-info/licenses/LICENSE", f"{licence} licence text\n")
    path = folder / f"{norm}-{version}-{tag}.whl"
    path.write_bytes(buffer.getvalue())
    return path


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("dys-bundle-")
        self.repo = self.tmp / "repo"
        weight_sha = hashlib.sha256(WEIGHT_BYTES).hexdigest()
        python_sha = hashlib.sha256(PYTHON_BYTES).hexdigest()
        files = {
            ".gitattributes": "* text=auto eol=lf\n*.ps1 text eol=crlf\n",
            "LICENSE": "licence text\n",
            "NOTICE.md": "# notices\n",
            "README.md": "# demo\n",
            "docs/CONTRACT.md": "# contract\n",
            "docs/INSTALL-WINDOWS.md": "# install on Windows\n",
            "docs/other.md": "not bundled\n",
            "spec/golden/split-golden.json": "{}\n",
            "install/Install-DefectYolo.ps1": "Write-Host 'install'\n",
            "install/DefectYolo.Common.ps1": (f"$DY = @{{\n    PythonVersion = '3.11.9'\n    PythonSha256  = '{python_sha}'\n"
                                              f"    Weights = @{{\n        'yolo26n-cls.pt' = '{weight_sha}'\n    }}\n}}\n"),
            "trainer/requirements.txt": "torch==2.6.0\nnumpy==2.4.6\n",
            "trainer/requirements/common.txt": "# shared\nnumpy==2.4.6\n",
            "trainer/requirements/cpu.txt": "torch==2.6.0+cpu\ntorchvision==0.21.0+cpu\n-r common.txt\n",
            "trainer/requirements/cu124.txt": "torch==2.6.0+cu124\ntorchvision==0.21.0+cu124\n-r common.txt\n",
            "trainer/README.md": "# trainer\n",
            "trainer/dys_trainer/__init__.py": (TRAINER_DIR / "dys_trainer" / "__init__.py").read_text(encoding="utf-8"),
            "trainer/dys_trainer/run.py": "print('hello')\r\n",
            "inference/Program.cs": "class P {}\n",
            ".github/workflows/ci.yml": "name: ci\n",
        }
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "first")
        self.version = build_bundle.version_of({"trainer/dys_trainer/__init__.py": (
            (self.repo / "trainer/dys_trainer/__init__.py").read_bytes(), 0)})

    def tearDown(self):
        remove(self.tmp)

    def build(self, out: str, **kw):
        kw.setdefault("inference", None)
        return build_bundle.build(self.repo, self.tmp / out, log=quiet, **kw)

    def read(self, result):
        with zipfile.ZipFile(result["zip"]) as zf:
            root = f"defect-yolo-service-{self.version}/"
            return {n[len(root):]: zf.read(n) for n in zf.namelist()}, zf.infolist()

    def test_reproducible_code_only_bundle(self):
        a = self.build("out-a")
        b = self.build("out-b")
        self.assertEqual(a["zip"].read_bytes(), b["zip"].read_bytes())
        self.assertEqual(a["sha256"], b["sha256"])
        head = git(self.repo, "rev-parse", "HEAD")
        self.assertEqual(a["zip"].name, f"defect-yolo-service-{self.version}-{head[:12]}-noinference.zip")
        sha_line = (a["zip"].parent / (a["zip"].name + ".sha256")).read_text(encoding="ascii")
        self.assertEqual(sha_line, f"{hashlib.sha256(a['zip'].read_bytes()).hexdigest()}  {a['zip'].name}\n")

        files, infos = self.read(a)
        names = [i.filename for i in infos]
        self.assertEqual(names, sorted(names))
        self.assertEqual({i.date_time for i in infos}, {(2026, 1, 2, 3, 4, 6)})
        for expected in ("bundle.json", "INSTALL-WINDOWS.md", "notices.json", "LICENSE", "NOTICE.md",
                         "docs/CONTRACT.md", "docs/INSTALL-WINDOWS.md", "spec/golden/split-golden.json",
                         "install/Install-DefectYolo.ps1", "trainer/dys_trainer/__init__.py",
                         "trainer/requirements/cpu.txt", "trainer/requirements/common.txt"):
            self.assertIn(expected, files)
        for absent in ("inference/Program.cs", ".github/workflows/ci.yml", "docs/other.md", ".gitattributes"):
            self.assertNotIn(absent, files)
        self.assertFalse(any(r.startswith(("wheels/", "licenses/", "weights/", "python/", "inference/"))
                             for r in files))
        self.assertEqual(files["trainer/dys_trainer/run.py"], b"print('hello')\n")  # eol=lf applied
        self.assertEqual(files["install/Install-DefectYolo.ps1"], b"Write-Host 'install'\r\n")  # eol=crlf applied
        self.assertEqual(files["INSTALL-WINDOWS.md"], files["docs/INSTALL-WINDOWS.md"])
        bundle = json.loads(files["bundle.json"])
        notices = json.loads(files["notices.json"])
        listed = {f["path"]: f["sha256"] for f in bundle["files"]}
        for r in set(files) - {"bundle.json"}:
            self.assertEqual(listed[r], hashlib.sha256(files[r]).hexdigest(), r)
        self.assertEqual((bundle["format"], bundle["commit"], bundle["version"]), ("dys-bundle-2", head, self.version))
        self.assertEqual((bundle["contents"], bundle["wheels"], bundle["weights"], bundle["inference"]),
                         (["code"], {}, [], None))
        self.assertEqual(bundle["commitTimeUtc"], "2026-01-02T03:04:06Z")
        self.assertIn({"AGPL-3.0"}, [{c["license"]} for c in notices["components"] if c["distribution"] == "ultralytics"])
        text = a["zip"].read_bytes()
        self.assertNotIn(str(self.tmp).encode(), text)
        self.assertNotIn(str(Path.home()).encode(), text)

    def test_files_come_from_the_commit(self):
        first = git(self.repo, "rev-parse", "HEAD")
        (self.repo / "trainer/README.md").write_text("# trainer, second\n", encoding="utf-8")
        git(self.repo, "commit", "-q", "-am", "second", date="2026-01-03T00:00:00Z")
        old = self.build("out-old", commit=first)
        new = self.build("out-new")
        self.assertNotEqual(old["bundle"]["commit"], new["bundle"]["commit"])
        self.assertEqual(self.read(old)[0]["trainer/README.md"], b"# trainer\n")

    def test_refuses_uncommitted_work(self):
        (self.repo / "trainer/README.md").write_text("# changed\n", encoding="utf-8")
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out")
        self.assertIn("uncommitted", str(ctx.exception))
        self.assertIn("trainer/README.md", str(ctx.exception))
        git(self.repo, "checkout", "--", "trainer/README.md")
        (self.repo / "trainer" / "untracked.py").write_text("x = 1\n", encoding="utf-8")
        with self.assertRaises(build_bundle.BundleError):
            self.build("out")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(build_bundle.main(["--out", str(self.tmp / "out"), "--repo", str(self.repo),
                                                "--no-inference"]), 2)
        self.assertIn("untracked.py", err.getvalue())
        self.assertFalse(list((self.tmp / "out").glob("*.zip")) if (self.tmp / "out").exists() else [])

    def test_refuses_personal_names_and_paths(self):
        (self.repo / "trainer" / "notes.txt").write_text("written by ExamplePerson\n", encoding="utf-8")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "notes")
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out", forbid=["exampleperson"])
        self.assertIn("trainer/notes.txt", str(ctx.exception))
        self.build("out-ok", forbid=["examplepersons"])  # whole words only
        (self.repo / "trainer" / "path.txt").write_text(f"data in {Path.home() / 'data'}\n", encoding="utf-8")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "path")
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out")
        self.assertIn("trainer/path.txt", str(ctx.exception))

    def wheelhouse(self, variant="cpu", folder="wheels") -> Path:
        house = self.tmp / folder
        house.mkdir()
        fake_wheel(house, "torch", f"2.6.0+{variant}", "cp311-cp311-win_amd64", "BSD-3-Clause")
        fake_wheel(house, "torchvision", f"0.21.0+{variant}", "cp311-cp311-win_amd64", "BSD-3-Clause")
        fake_wheel(house, "numpy", "2.4.6", "cp311-cp311-win_amd64", "BSD-3-Clause")
        return house

    def test_wheels_per_variant(self):
        house = self.wheelhouse("cpu")
        (house / "readme.txt").write_text("not a wheel\n", encoding="utf-8")
        a = self.build("out-a", wheelhouse={"cpu": house})
        b = self.build("out-b", wheelhouse={"cpu": house})
        self.assertEqual(a["zip"].read_bytes(), b["zip"].read_bytes())
        self.assertTrue(a["zip"].name.endswith("-cpu-noinference.zip"))
        files, _ = self.read(a)
        for wheel in ("torch-2.6.0+cpu-cp311-cp311-win_amd64.whl", "numpy-2.4.6-cp311-cp311-win_amd64.whl"):
            self.assertEqual(files[f"wheels/cpu/{wheel}"], (house / wheel).read_bytes())
        self.assertNotIn("wheels/cpu/readme.txt", files)
        self.assertEqual(files["licenses/numpy-2.4.6/licenses/LICENSE"], b"BSD-3-Clause licence text\n")
        bundle = json.loads(files["bundle.json"])
        notices = json.loads(files["notices.json"])
        self.assertEqual(bundle["contents"], ["code", "wheels:cpu"])
        self.assertEqual(len(bundle["wheels"]["cpu"]), 3)
        self.assertEqual({w["distribution"] for w in notices["wheels"]["cpu"]}, {"torch", "torchvision", "numpy"})

    def test_an_incomplete_or_wrong_wheelhouse_is_refused(self):
        house = self.wheelhouse("cpu")
        (house / "numpy-2.4.6-cp311-cp311-win_amd64.whl").unlink()
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out", wheelhouse={"cpu": house})
        self.assertIn("none for numpy", str(ctx.exception))
        fake_wheel(house, "numpy", "2.4.5", "cp311-cp311-win_amd64")
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out", wheelhouse={"cpu": house})
        self.assertIn("not the pinned numpy==2.4.6", str(ctx.exception))
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out", wheelhouse={"cu124": self.wheelhouse("cpu", "other-wheels")})
        self.assertIn("not the pinned torch==2.6.0+cu124", str(ctx.exception))

    def test_weights_and_python_installer_are_checked_against_the_installer_pins(self):
        weights = self.tmp / "weights"
        weights.mkdir()
        (weights / "yolo26n-cls.pt").write_bytes(WEIGHT_BYTES)
        (weights / "unpinned.pt").write_bytes(b"x")
        installer = self.tmp / "python-3.11.9-amd64.exe"
        installer.write_bytes(PYTHON_BYTES)
        result = self.build("out", weights=weights, python_installer=installer)
        files, _ = self.read(result)
        self.assertEqual(files["weights/yolo26n-cls.pt"], WEIGHT_BYTES)
        self.assertNotIn("weights/unpinned.pt", files)
        self.assertEqual(files["python/python-3.11.9-amd64.exe"], PYTHON_BYTES)
        bundle = json.loads(files["bundle.json"])
        self.assertEqual((bundle["weights"], bundle["pythonInstaller"]), (["yolo26n-cls.pt"], "python-3.11.9-amd64.exe"))
        self.assertTrue(result["zip"].name.endswith("-weights-python-noinference.zip"))
        (weights / "yolo26n-cls.pt").write_bytes(b"changed")
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out2", weights=weights)
        self.assertIn("not the pinned", str(ctx.exception))
        installer.write_bytes(b"changed")
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out3", python_installer=installer)
        self.assertIn("pinned SHA-256", str(ctx.exception))
        other = self.tmp / "python-3.12.0-amd64.exe"
        other.write_bytes(b"x")
        with self.assertRaises(build_bundle.BundleError):
            self.build("out4", python_installer=other)

    def test_a_given_inference_publish_is_carried_and_scanned(self):
        publish = self.tmp / "publish"
        publish.mkdir()
        (publish / "DefectYolo.Inference.exe").write_bytes(b"MZ stand-in")
        (publish / "appsettings.json").write_text("{}\n", encoding="utf-8")
        result = self.build("out", inference=publish)
        files, infos = self.read(result)
        self.assertEqual(files["inference/DefectYolo.Inference.exe"], b"MZ stand-in")
        self.assertIn("inference", json.loads(files["bundle.json"])["contents"])
        self.assertFalse(result["zip"].name.endswith("-noinference.zip"))
        (publish / "leak.dll").write_bytes(("built in " + str(Path.home())).encode("utf-16-le"))
        with self.assertRaises(build_bundle.BundleError) as ctx:
            self.build("out2", inference=publish)
        self.assertIn("inference/leak.dll", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
