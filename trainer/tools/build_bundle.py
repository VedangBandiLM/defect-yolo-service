"""Builds the trainer's offline bundle: one zip made from a git commit, the same bytes every time.

    python trainer/tools/build_bundle.py --out dist [--commit HEAD] [--wheelhouse DIR] [--forbid WORD ...]

- The files come from `git archive` of the commit, never from the working folder, and the build refuses when the
  working folder has uncommitted changes.
- Reproducible: entries sorted, every timestamp set to the commit's time, fixed permissions and compression, and no
  build time, user name or path written anywhere.
- Adds bundle.json (commit, versions, the SHA-256 of every file), requirements.lock.txt, INSTALL.md and notices.json,
  and writes <zip>.sha256 beside the zip.
- Wheels are optional: --wheelhouse copies the .whl files of a local folder into wheels/ (nothing is downloaded), and
  their licence files into licenses/. Without it the bundle holds the code only.
- Refuses to build when a file of the commit contains the user name, the home folder or a --forbid word.

Standard library only, so it runs before anything is installed.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import time
import zipfile
from email.parser import HeaderParser
from pathlib import Path, PurePosixPath

BUNDLE_FORMAT = "dys-trainer-bundle-1"
NAME = "defect-yolo-trainer"
# what the trainer needs from the repository; the inference service, CI files and the rest stay out
INCLUDE = ("trainer/", "spec/", "docs/CONTRACT.md", "docs/LICENSING.md", "LICENSE", "NOTICE.md", "README.md")
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache"}
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)

# the trainer's direct dependencies, as NOTICE.md lists them
THIRD_PARTY = [
    {"name": "Ultralytics YOLO", "distribution": "ultralytics", "license": "AGPL-3.0",
     "url": "https://github.com/ultralytics/ultralytics"},
    {"name": "PyTorch", "distribution": "torch", "license": "BSD-3-Clause", "url": "https://github.com/pytorch/pytorch"},
    {"name": "torchvision", "distribution": "torchvision", "license": "BSD-3-Clause",
     "url": "https://github.com/pytorch/vision"},
    {"name": "ONNX", "distribution": "onnx", "license": "Apache-2.0", "url": "https://github.com/onnx/onnx"},
    {"name": "onnxslim", "distribution": "onnxslim", "license": "MIT", "url": "https://github.com/inisis/OnnxSlim"},
    {"name": "ONNX Runtime", "distribution": "onnxruntime", "license": "MIT",
     "url": "https://github.com/microsoft/onnxruntime"},
    {"name": "NumPy", "distribution": "numpy", "license": "BSD-3-Clause", "url": "https://github.com/numpy/numpy"},
    {"name": "OpenCV (opencv-python)", "distribution": "opencv-python", "license": "Apache-2.0",
     "url": "https://github.com/opencv/opencv-python"},
    {"name": "Pillow", "distribution": "pillow", "license": "MIT-CMU", "url": "https://github.com/python-pillow/Pillow"},
    {"name": "psutil", "distribution": "psutil", "license": "BSD-3-Clause", "url": "https://github.com/giampaolo/psutil"},
]

LICENSE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS)[^/]*$", re.IGNORECASE)


class BundleError(Exception):
    pass


def git(repo: Path, *args: str, binary: bool = False):
    cmd = ["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise BundleError(f"git {' '.join(args)} failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout if binary else proc.stdout.decode("utf-8").strip()


def wanted(path: str) -> bool:
    if any(part in EXCLUDE_PARTS for part in PurePosixPath(path).parts) or path.endswith((".pyc", ".pyo")):
        return False
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in INCLUDE)


def read_commit(repo: Path, commit: str) -> tuple[str, int, dict[str, tuple[bytes, int]]]:
    """(full hash, commit time, {path: (bytes, mode)}) for the wanted files of the commit."""
    full = git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    when = int(git(repo, "show", "-s", "--format=%ct", full))
    tar_bytes = git(repo, "archive", "--format=tar", full, binary=True)
    files: dict[str, tuple[bytes, int]] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        for member in tar.getmembers():
            if member.isdir() or member.name == "pax_global_header" or not wanted(member.name):
                continue
            if not member.isfile():
                raise BundleError(f"{member.name}: links are not allowed in the bundle")
            data = tar.extractfile(member).read()
            files[member.name] = (data, 0o755 if member.mode & 0o111 else 0o644)
    if "trainer/dys_trainer/__init__.py" not in files:
        raise BundleError(f"commit {full[:12]} has no trainer/dys_trainer/__init__.py")
    return full, when, files


def check_clean(repo: Path) -> None:
    status = git(repo, "status", "--porcelain")
    if status:
        lines = status.splitlines()
        shown = "\n  ".join(lines[:10]) + ("\n  ..." if len(lines) > 10 else "")
        raise BundleError(f"the working folder has uncommitted changes; commit or stash them first:\n  {shown}")


def personal_words(extra: list[str]) -> list[str]:
    words = [w for w in extra if w]
    try:
        user = getpass.getuser()
        if len(user) >= 3:
            words.append(user)
    except Exception:
        pass
    home = str(Path.home())
    if len(home) > 3:
        words += [home, home.replace("\\", "/")]
    return words


def scan(files: dict[str, bytes], words: list[str]) -> list[str]:
    """Paths of files that contain one of the words (case ignored; whole words for plain names)."""
    patterns = []
    for w in words:
        body = re.escape(w)
        if re.fullmatch(r"\w+", w):
            body = rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])"
        patterns.append((w, re.compile(body, re.IGNORECASE)))
    found = []
    for path, data in sorted(files.items()):
        text = data.decode("utf-8", "ignore")
        for word, p in patterns:
            if p.search(text) or p.search(path):
                found.append(f"{path}: contains '{word}'")
                break
    return found


def version_of(files: dict) -> str:
    text = files["trainer/dys_trainer/__init__.py"][0].decode("utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise BundleError("no __version__ in trainer/dys_trainer/__init__.py")
    return m.group(1)


def wheel_info(path: Path) -> tuple[dict, dict[str, bytes]]:
    """A wheel's notice entry and its licence files (name inside licenses/ -> bytes)."""
    data = path.read_bytes()
    entry = {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "sizeBytes": len(data)}
    licences: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = sorted(zf.namelist())
            meta_name = next((n for n in names if n.count("/") == 1 and n.endswith(".dist-info/METADATA")), None)
            if meta_name:
                meta = HeaderParser().parsestr(zf.read(meta_name).decode("utf-8", "replace"))
                entry["distribution"] = meta.get("Name", "")
                entry["version"] = meta.get("Version", "")
                lic = meta.get("License-Expression") or (meta.get("License") or "").strip()
                if not lic or len(lic) > 80:  # some packages paste the whole licence text here
                    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or []
                                   if c.startswith("License ::")]
                    lic = "; ".join(classifiers) or ("see licence file" if lic else "not stated")
                entry["license"] = lic
                dist_dir = meta_name.split("/")[0]
                folder = f"{entry['distribution'] or path.stem}-{entry['version']}"
                for n in names:
                    if n.startswith(dist_dir + "/") and not n.endswith("/") and LICENSE_FILE.search(n[len(dist_dir) + 1:]):
                        licences[f"{folder}/{n[len(dist_dir) + 1:]}"] = zf.read(n)
    except zipfile.BadZipFile as e:
        raise BundleError(f"{path.name} is not a wheel: {e}")
    entry["licenseFiles"] = sorted(f"licenses/{k}" for k in licences)
    return entry, licences


def install_text(version: str, commit: str, wheels: list[dict]) -> str:
    offline = bool(wheels)
    lines = [
        f"# Installing the defect YOLO trainer {version}",
        "",
        f"Built from commit `{commit}`. `bundle.json` lists every file with its SHA-256; the `.sha256` file beside the",
        "zip holds the zip's own.",
        "",
        "## 1. Python",
        "",
        "Install Python 3.11 (64-bit). Open a terminal in the folder of this file.",
        "",
        "## 2. A virtual environment",
        "",
        "```",
        "python -m venv .venv",
        ".venv\\Scripts\\activate          (Windows)",
        "source .venv/bin/activate       (Linux)",
        "```",
        "",
        "## 3. The packages",
        "",
    ]
    if offline:
        lines += [
            "This bundle carries its wheels in `wheels/`, so no network is needed:",
            "",
            "```",
            "pip install --no-index --find-links wheels -r requirements.lock.txt",
            "```",
            "",
        ]
    else:
        lines += [
            "This bundle holds the code only. Install the pinned packages from the network. For an NVIDIA GPU with",
            "CUDA 12.4 drivers:",
            "",
            "```",
            "pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124",
            "pip install -r requirements.lock.txt",
            "```",
            "",
            "For the CPU only, use `https://download.pytorch.org/whl/cpu` as the index URL in the first line.",
            "",
            "To make an offline bundle, fill a folder with those wheels (`pip download`) on a machine with network",
            "access and build the bundle again with `--wheelhouse <folder>`.",
            "",
        ]
    lines += [
        "## 4. Base weights",
        "",
        "The trainer never downloads anything. Put the Ultralytics base weights it should offer (for example",
        "`yolo26n-cls.pt`, `yolo26n-seg.pt`, `yolo26n.pt`) in one folder and name it with `--weights-dir` or the",
        "environment variable `DYS_WEIGHTS_DIR`. The weights are AGPL-3.0; see `docs/LICENSING.md`.",
        "",
        "## 5. Check and start",
        "",
        "```",
        "cd trainer",
        "python -m dys_trainer doctor --weights-dir <weights folder>",
        "python -m dys_trainer doctor --full --weights-dir <weights folder>",
        "python -m dys_trainer serve --data-root <data folder> --weights-dir <weights folder>",
        "```",
        "",
        "`doctor --full` trains a tiny model for one epoch. The service listens on 127.0.0.1:5180;",
        "`trainer/README.md` describes it and `docs/CONTRACT.md` holds the API.",
        "",
        "## Licences",
        "",
        "The trainer is AGPL-3.0 (`LICENSE`). `notices.json` and `NOTICE.md` list the third-party parts and their",
        "licences" + ("; `licenses/` holds the licence files the wheels carry." if offline else "."),
        "",
    ]
    return "\n".join(lines)


def zip_time(epoch: int) -> tuple:
    t = time.gmtime(epoch)
    stamp = (t.tm_year, t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec - t.tm_sec % 2)
    return max(stamp, ZIP_EPOCH)


def write_zip(target: Path, root: str, entries: dict[str, tuple[bytes, int]], when: tuple) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name in sorted(entries):
            data, mode = entries[name]
            info = zipfile.ZipInfo(f"{root}/{name}", date_time=when)
            info.create_system = 3  # the same on every OS, so the permissions below are read the same way
            info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
            already = name.endswith((".whl", ".zip", ".png", ".jpg", ".gz"))
            info.compress_type = zipfile.ZIP_STORED if already else zipfile.ZIP_DEFLATED
            zf.writestr(info, data, compresslevel=None if already else 9)
    data = buffer.getvalue()
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return data


def build(repo: Path, out_dir: Path, commit: str = "HEAD", wheelhouse: Path | None = None,
          forbid: list[str] | None = None, log=print) -> dict:
    """Builds the bundle; returns {'zip', 'sha256', 'bundle'}."""
    repo = Path(git(Path(repo), "rev-parse", "--show-toplevel"))
    check_clean(repo)
    full, when_epoch, files = read_commit(repo, commit)
    bad = scan({p: d for p, (d, _) in files.items()}, personal_words(forbid or []))
    if bad:
        raise BundleError("personal names or paths found; remove them from the commit first:\n  " + "\n  ".join(bad))
    version = version_of(files)

    entries = dict(files)
    lock = files.get("trainer/requirements.lock.txt") or files.get("trainer/requirements.txt")
    if lock is None:
        raise BundleError("the commit has neither trainer/requirements.lock.txt nor trainer/requirements.txt")
    entries["requirements.lock.txt"] = (lock[0], 0o644)

    wheels: list[dict] = []
    if wheelhouse is not None:
        found = sorted(Path(wheelhouse).glob("*.whl"), key=lambda p: p.name)
        if not found:
            raise BundleError(f"no .whl files in the wheelhouse folder {Path(wheelhouse).name}")
        for w in found:
            entry, licences = wheel_info(w)
            wheels.append(entry)
            entries[f"wheels/{w.name}"] = (w.read_bytes(), 0o644)
            for name, data in licences.items():
                entries[f"licenses/{name}"] = (data, 0o644)

    entries["INSTALL.md"] = (install_text(version, full, wheels).encode("utf-8"), 0o644)
    notices = {"format": "dys-notices-1", "project": {"name": NAME, "license": "AGPL-3.0", "file": "LICENSE"},
               "components": THIRD_PARTY, "wheels": wheels,
               "note": "The full list of installed packages with exact versions is requirements.lock.txt."}
    entries["notices.json"] = (json.dumps(notices, indent=2, ensure_ascii=False).encode("utf-8") + b"\n", 0o644)

    commit_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when_epoch))
    bundle = {
        "format": BUNDLE_FORMAT, "name": NAME, "version": version, "commit": full, "commitTimeUtc": commit_utc,
        "python": "3.11", "contents": "code and wheels" if wheels else "code only",
        "requirements": "requirements.lock.txt", "wheels": [w["file"] for w in wheels],
        "files": [{"path": p, "sha256": hashlib.sha256(d).hexdigest(), "sizeBytes": len(d)}
                  for p, (d, _) in sorted(entries.items())],
    }
    entries["bundle.json"] = (json.dumps(bundle, indent=2, ensure_ascii=False).encode("utf-8") + b"\n", 0o644)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = f"{NAME}-{version}"
    suffix = "" if not wheels else "-offline"
    target = out_dir / f"{root}-{full[:12]}{suffix}.zip"
    data = write_zip(target, root, entries, zip_time(when_epoch))
    digest = hashlib.sha256(data).hexdigest()
    (out_dir / (target.name + ".sha256")).write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    log(f"{target.name}: {len(entries)} files, {len(data) / 1e6:.1f} MB, sha256 {digest}")
    return {"zip": target, "sha256": digest, "bundle": bundle}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the trainer's offline bundle from a git commit.")
    p.add_argument("--out", required=True, help="folder for the zip and its .sha256")
    p.add_argument("--commit", default="HEAD", help="commit to bundle (default HEAD)")
    p.add_argument("--repo", default=str(Path(__file__).resolve().parent), help="a folder inside the repository")
    p.add_argument("--wheelhouse", help="local folder of .whl files to carry (nothing is downloaded)")
    p.add_argument("--forbid", action="append", default=[], help="a word no file may contain (repeatable)")
    a = p.parse_args(argv)
    try:
        build(Path(a.repo), Path(a.out), a.commit, Path(a.wheelhouse) if a.wheelhouse else None, a.forbid)
    except BundleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
