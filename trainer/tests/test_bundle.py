"""The offline bundle: built from a commit, byte-for-byte reproducible, refuses uncommitted work and personal paths."""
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


def git(repo: Path, *args: str, date: str = "2026-01-02T03:04:06Z") -> str:
    env = {**GIT_ENV, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise AssertionError(f"git {args}: {proc.stderr}")
    return proc.stdout.strip()


def quiet(*_):
    pass


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir("dys-bundle-")
        self.repo = self.tmp / "repo"
        files = {
            ".gitattributes": "* text=auto eol=lf\n",
            "LICENSE": "licence text\n",
            "NOTICE.md": "# notices\n",
            "README.md": "# demo\n",
            "docs/CONTRACT.md": "# contract\n",
            "docs/other.md": "not bundled\n",
            "spec/golden/split-golden.json": "{}\n",
            "trainer/requirements.txt": "numpy==2.4.6\n",
            "trainer/requirements.lock.txt": "numpy==2.4.6\nultralytics==8.4.251\n",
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

    def tearDown(self):
        remove(self.tmp)

    def build(self, out: str, **kw):
        return build_bundle.build(self.repo, self.tmp / out, log=quiet, **kw)

    def test_reproducible_code_only_bundle(self):
        a = self.build("out-a")
        b = self.build("out-b")
        self.assertEqual(a["zip"].read_bytes(), b["zip"].read_bytes())
        self.assertEqual(a["sha256"], b["sha256"])
        head = git(self.repo, "rev-parse", "HEAD")
        version = build_bundle.version_of({"trainer/dys_trainer/__init__.py": (
            (self.repo / "trainer/dys_trainer/__init__.py").read_bytes(), 0)})
        self.assertEqual(a["zip"].name, f"defect-yolo-trainer-{version}-{head[:12]}.zip")
        sha_line = (a["zip"].parent / (a["zip"].name + ".sha256")).read_text(encoding="ascii")
        self.assertEqual(sha_line, f"{hashlib.sha256(a['zip'].read_bytes()).hexdigest()}  {a['zip'].name}\n")

        root = f"defect-yolo-trainer-{version}/"
        with zipfile.ZipFile(a["zip"]) as zf:
            infos = zf.infolist()
            names = [i.filename for i in infos]
            self.assertEqual(names, sorted(names))
            self.assertTrue(all(n.startswith(root) for n in names))
            self.assertEqual({i.date_time for i in infos}, {(2026, 1, 2, 3, 4, 6)})
            rel = {n[len(root):] for n in names}
            for expected in ("bundle.json", "INSTALL.md", "notices.json", "requirements.lock.txt", "LICENSE",
                             "NOTICE.md", "docs/CONTRACT.md", "spec/golden/split-golden.json",
                             "trainer/dys_trainer/__init__.py", "trainer/requirements.lock.txt"):
                self.assertIn(expected, rel)
            for absent in ("inference/Program.cs", ".github/workflows/ci.yml", "docs/other.md", ".gitattributes"):
                self.assertNotIn(absent, rel)
            self.assertFalse(any(r.startswith(("wheels/", "licenses/")) for r in rel))
            bundle = json.loads(zf.read(root + "bundle.json"))
            self.assertEqual(zf.read(root + "requirements.lock.txt"), b"numpy==2.4.6\nultralytics==8.4.251\n")
            self.assertEqual(zf.read(root + "trainer/dys_trainer/run.py"), b"print('hello')\n")  # eol=lf applied
            install = zf.read(root + "INSTALL.md").decode("utf-8")
            notices = json.loads(zf.read(root + "notices.json"))
            listed = {f["path"]: f["sha256"] for f in bundle["files"]}
            for r in rel - {"bundle.json"}:
                self.assertEqual(listed[r], hashlib.sha256(zf.read(root + r)).hexdigest(), r)
        self.assertEqual((bundle["format"], bundle["commit"], bundle["version"]), ("dys-trainer-bundle-1", head, version))
        self.assertEqual((bundle["contents"], bundle["wheels"]), ("code only", []))
        self.assertEqual(bundle["commitTimeUtc"], "2026-01-02T03:04:06Z")
        self.assertIn(head, install)
        self.assertIn("download.pytorch.org/whl/cpu", install)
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
        with zipfile.ZipFile(old["zip"]) as zf:
            name = next(n for n in zf.namelist() if n.endswith("/trainer/README.md"))
            self.assertEqual(zf.read(name), b"# trainer\n")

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
            self.assertEqual(build_bundle.main(["--out", str(self.tmp / "out"), "--repo", str(self.repo)]), 2)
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

    def test_wheels_from_a_local_wheelhouse(self):
        house = self.tmp / "wheelhouse"
        house.mkdir()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("demo_pkg/__init__.py", "")
            zf.writestr("demo_pkg-1.2.3.dist-info/METADATA",
                        "Metadata-Version: 2.4\nName: demo-pkg\nVersion: 1.2.3\nLicense-Expression: MIT\n")
            zf.writestr("demo_pkg-1.2.3.dist-info/licenses/LICENSE", "MIT licence text\n")
        (house / "demo_pkg-1.2.3-py3-none-any.whl").write_bytes(buffer.getvalue())
        (house / "readme.txt").write_text("not a wheel\n", encoding="utf-8")
        a = self.build("out-a", wheelhouse=house)
        b = self.build("out-b", wheelhouse=house)
        self.assertEqual(a["zip"].read_bytes(), b["zip"].read_bytes())
        self.assertTrue(a["zip"].name.endswith("-offline.zip"))
        with zipfile.ZipFile(a["zip"]) as zf:
            root = zf.namelist()[0].split("/")[0] + "/"
            rel = {n[len(root):] for n in zf.namelist()}
            self.assertIn("wheels/demo_pkg-1.2.3-py3-none-any.whl", rel)
            self.assertNotIn("wheels/readme.txt", rel)
            self.assertEqual(zf.read(root + "licenses/demo-pkg-1.2.3/licenses/LICENSE"), b"MIT licence text\n")
            self.assertEqual(zf.read(root + "wheels/demo_pkg-1.2.3-py3-none-any.whl"), buffer.getvalue())
            notices = json.loads(zf.read(root + "notices.json"))
            install = zf.read(root + "INSTALL.md").decode("utf-8")
        wheel = notices["wheels"][0]
        self.assertEqual((wheel["distribution"], wheel["version"], wheel["license"]), ("demo-pkg", "1.2.3", "MIT"))
        self.assertEqual(wheel["sha256"], hashlib.sha256(buffer.getvalue()).hexdigest())
        self.assertEqual(a["bundle"]["contents"], "code and wheels")
        self.assertIn("--no-index --find-links wheels", install)
        empty = self.tmp / "empty-house"
        empty.mkdir()
        with self.assertRaises(build_bundle.BundleError):
            self.build("out-c", wheelhouse=empty)


if __name__ == "__main__":
    unittest.main()
