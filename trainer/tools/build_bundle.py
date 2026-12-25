"""Builds the offline bundle for a site PC: one zip made from a git commit, the same bytes every time.

    python trainer/tools/build_bundle.py --out dist [--commit HEAD] [--wheelhouse cu124] [--weights DIR]
                                         [--python-installer python-3.11.9-amd64.exe] [--no-inference] [--forbid WORD]

The zip holds everything install/Install-DefectYolo.ps1 needs on a PC without network access:

    defect-yolo-service-<version>/
      install/              the installer, the readiness check and the uninstaller
      trainer/              the trainer, with its locks in trainer/requirements/
      inference/            the inference service, published self-contained for win-x64 (dotnet publish)
      INSTALL-WINDOWS.md    the installation guide (docs/INSTALL-WINDOWS.md)
      docs/, spec/, LICENSE, NOTICE.md, README.md
      bundle.json           commit, versions, contents and the SHA-256 of every file
      notices.json          third-party parts and their licences
      wheels/<variant>/     optional (--wheelhouse): every wheel of that PyTorch variant's lock, cp311 win_amd64
      weights/              optional (--weights): Ultralytics base weights, checked against the installer's pins
      python/               optional (--python-installer): the Python 3.11 installer
      licenses/             the licence files the wheels carry

- The files come from `git archive` of the commit, never from the working folder, and the build refuses when the
  working folder has uncommitted changes. The inference service is built from that same commit, in a temporary
  folder, with deterministic settings and no debug symbols.
- Reproducible: entries sorted, every timestamp set to the commit's time, fixed permissions and compression, and no
  build time, user name or path written anywhere. <zip>.sha256 is written beside the zip.
- Refuses to build when a file of the commit, or of the inference build, contains the user name, the home folder or a
  --forbid word.
- --wheelhouse VARIANT runs `pip download` for the variant's lock (cp311, win_amd64; nothing is installed) into
  --wheel-cache, and reuses wheels already there. Repeat it for more variants.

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
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from email.parser import HeaderParser
from pathlib import Path, PurePosixPath

BUNDLE_FORMAT = "dys-bundle-2"
NAME = "defect-yolo-service"
# what the site PC needs from the repository; CI files, the inference sources and the rest stay out
INCLUDE = ("trainer/", "install/", "spec/", "docs/CONTRACT.md", "docs/LICENSING.md", "docs/INSTALL-WINDOWS.md",
           "LICENSE", "NOTICE.md", "README.md")
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache"}
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
VARIANTS = ("cu124", "cu128", "cpu")
TORCH_INDEX = "https://download.pytorch.org/whl/"
PINS_FILE = "install/DefectYolo.Common.ps1"  # the installer's weight and Python pins: one source of truth
PROJECT = "inference/src/DefectYolo.Inference/DefectYolo.Inference.csproj"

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
    {"name": ".NET runtime and ASP.NET Core (in inference/)", "distribution": None, "license": "MIT",
     "url": "https://github.com/dotnet/runtime"},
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


def wanted(path: str, include=INCLUDE) -> bool:
    if any(part in EXCLUDE_PARTS for part in PurePosixPath(path).parts) or path.endswith((".pyc", ".pyo")):
        return False
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in include)


def read_commit(repo: Path, commit: str, include=INCLUDE) -> tuple[str, int, dict[str, tuple[bytes, int]]]:
    """(full hash, commit time, {path: (bytes, mode)}) for the wanted files of the commit."""
    full = git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    when = int(git(repo, "show", "-s", "--format=%ct", full))
    tar_bytes = git(repo, "archive", "--format=tar", full, binary=True)
    files: dict[str, tuple[bytes, int]] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        for member in tar.getmembers():
            if member.isdir() or member.name == "pax_global_header" or not wanted(member.name, include):
                continue
            if not member.isfile():
                raise BundleError(f"{member.name}: links are not allowed in the bundle")
            data = tar.extractfile(member).read()
            files[member.name] = (data, 0o755 if member.mode & 0o111 else 0o644)
    if include is INCLUDE and "trainer/dys_trainer/__init__.py" not in files:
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


def word_patterns(words: list[str]) -> list[tuple[str, re.Pattern]]:
    patterns = []
    for w in words:
        body = re.escape(w)
        if re.fullmatch(r"\w+", w):
            body = rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])"
        patterns.append((w, re.compile(body, re.IGNORECASE)))
    return patterns


def scan(files: dict[str, bytes], words: list[str], binary: bool = False) -> list[str]:
    """Paths of files that contain one of the words (case ignored; whole words for plain names). With binary, UTF-16
    text is searched too, as Windows programs store strings."""
    patterns = word_patterns(words)
    found = []
    for path, data in sorted(files.items()):
        texts = [data.decode("utf-8", "ignore")]
        if binary:
            texts += [data.decode("utf-16-le", "ignore"), data[1:].decode("utf-16-le", "ignore")]
        for word, p in patterns:
            if p.search(path) or any(p.search(t) for t in texts):
                found.append(f"{path}: contains '{word}'")
                break
    return found


def version_of(files: dict) -> str:
    text = files["trainer/dys_trainer/__init__.py"][0].decode("utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise BundleError("no __version__ in trainer/dys_trainer/__init__.py")
    return m.group(1)


# ---------------------------------------------------------------------------------------------- pins and locks


def installer_pins(files: dict) -> dict:
    """The weight and Python pins of install/DefectYolo.Common.ps1: {'weights': {name: sha}, 'python': (name, sha)}."""
    entry = files.get(PINS_FILE)
    if entry is None:
        return {"weights": {}, "python": None}
    text = entry[0].decode("utf-8")
    weights = dict(re.findall(r"'(yolo[\w.-]+\.pt)'\s*=\s*'([0-9a-f]{64})'", text))
    version = re.search(r"PythonVersion\s*=\s*'([\d.]+)'", text)
    sha = re.search(r"PythonSha256\s*=\s*'([0-9a-f]{64})'", text)
    python = (f"python-{version.group(1)}-amd64.exe", sha.group(1)) if version and sha else None
    return {"weights": weights, "python": python}


def lock_pins(files: dict, variant: str) -> dict[str, str]:
    """name -> version of the variant's lock in the commit, following `-r` includes."""
    def read(path: str, seen: set) -> dict:
        if path in seen:
            return {}
        seen.add(path)
        entry = files.get(path)
        if entry is None:
            raise BundleError(f"the commit has no {path}")
        pins = {}
        for raw in entry[0].decode("utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            m = re.match(r"^(?:-r|--requirement)\s*(\S+)$", line)
            if m:
                pins.update(read(str(PurePosixPath(path).parent / m.group(1)), seen))
            elif "==" in line and not line.startswith("-"):
                name, version = line.split("==", 1)
                pins[normal_name(name)] = version.split(";", 1)[0].split()[0].strip()
        return pins
    return read(f"trainer/requirements/{variant}.txt", set())


def normal_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def wheel_name_version(filename: str) -> tuple[str, str]:
    parts = filename[:-4].split("-")
    if len(parts) < 5:
        raise BundleError(f"{filename} is not a wheel file name")
    return normal_name(parts[0]), parts[1]


def check_wheelhouse(folder: Path, pins: dict[str, str], variant: str) -> list[Path]:
    """The wheels for every pin of the lock, exactly one each; extra or missing wheels are an error."""
    found: dict[str, list[Path]] = {}
    for w in sorted(Path(folder).glob("*.whl"), key=lambda p: p.name):
        name, version = wheel_name_version(w.name)
        found.setdefault(name, []).append(w)
        if name not in pins:
            raise BundleError(f"wheels for {variant}: {w.name} is not in the {variant} lock")
        if version != pins[name]:
            raise BundleError(f"wheels for {variant}: {w.name} is not the pinned {name}=={pins[name]}")
    missing = sorted(n for n in pins if n not in found)
    if missing:
        raise BundleError(f"wheels for {variant}: none for {', '.join(missing)}")
    double = sorted(n for n, ws in found.items() if len(ws) > 1)
    if double:
        raise BundleError(f"wheels for {variant}: more than one wheel for {', '.join(double)}")
    return [ws[0] for _, ws in sorted(found.items())]


def download_wheels(variant: str, pins: dict[str, str], cache: Path, log=print) -> Path:
    """pip download of the variant's lock for cp311 win_amd64 into cache/<variant>; reuses a complete cache."""
    target = Path(cache) / variant
    target.mkdir(parents=True, exist_ok=True)
    try:
        check_wheelhouse(target, pins, variant)
        log(f"wheels for {variant}: all {len(pins)} already in {target}")
        return target
    except BundleError:
        pass
    common = [sys.executable, "-m", "pip", "download", "--disable-pip-version-check", "--no-deps", "--dest",
              str(target), "--only-binary=:all:", "--platform", "win_amd64", "--python-version", "3.11",
              "--implementation", "cp", "--abi", "cp311"]
    torch = [f"{n}=={pins[n]}" for n in ("torch", "torchvision")]
    rest = [f"{n}=={v}" for n, v in sorted(pins.items()) if n not in ("torch", "torchvision")]
    for args in (common + ["--index-url", TORCH_INDEX + variant] + torch, common + rest):
        log("running: " + " ".join(a if " " not in a else f'"{a}"' for a in args[1:]))
        proc = subprocess.run(args)
        if proc.returncode != 0:
            raise BundleError(f"pip download for {variant} failed (exit code {proc.returncode})")
    check_wheelhouse(target, pins, variant)
    return target


def wheel_info(path: Path) -> tuple[dict, dict[str, bytes]]:
    """A wheel's notice entry and its licence files (name inside licenses/ -> bytes)."""
    entry = {"file": path.name, "sha256": sha256_path(path), "sizeBytes": path.stat().st_size}
    licences: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(path) as zf:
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


# ---------------------------------------------------------------------------------------------- inference


def publish_inference(repo: Path, commit: str, work: Path, log=print) -> tuple[dict[str, Path], dict]:
    """dotnet publish of the commit's inference service (self-contained win-x64) in `work`. Returns the files and
    build facts. The sources come from `git archive`, so nothing of the working folder leaks in."""
    dotnet = shutil.which("dotnet")
    if not dotnet:
        raise BundleError("dotnet is not installed: install the .NET 10 SDK, or build with --no-inference")
    sdk = subprocess.run([dotnet, "--version"], capture_output=True, text=True).stdout.strip()
    src = work.resolve() / "src"  # the long form: a short (8.3) temp path would not match the PathMap below
    tar_bytes = git(repo, "archive", "--format=tar", commit, "inference", binary=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        tar.extractall(src)  # our own commit's files, from git archive
    project = src / PROJECT
    if not project.is_file():
        raise BundleError(f"the commit has no {PROJECT}")
    out = work / "publish"
    args = [dotnet, "publish", str(project), "-p:PublishProfile=win-x64", f"-p:PublishDir={out}{os.sep}",
            "-p:ContinuousIntegrationBuild=true", "-p:Deterministic=true", "-p:DebugType=none",
            "-p:DebugSymbols=false", "-p:GenerateDocumentationFile=false", "-p:IsTransformWebConfigDisabled=true",
            # the temporary folder's path would otherwise reach the assembly (the names of file-local types,
            # such as the regex generator's, carry a hash of their source path)
            f"-p:PathMap={src}{os.sep}=/_/",
            "-p:UseSharedCompilation=false", "-nodeReuse:false", "-nologo"]  # no build servers left running
    log("running: dotnet publish (self-contained win-x64) of the commit's inference service, SDK " + sdk)
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1")
    proc = subprocess.run(args, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not (out / "DefectYolo.Inference.exe").is_file():
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise BundleError(f"dotnet publish failed (exit code {proc.returncode}):\n{tail}")
    files = {p.relative_to(out).as_posix(): p for p in sorted(out.rglob("*")) if p.is_file()}
    return files, {"built": True, "dotnetSdk": sdk, "runtimeIdentifier": "win-x64", "selfContained": True}


# ---------------------------------------------------------------------------------------------- zip


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry_sha(value) -> tuple[str, int]:
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest(), len(value)
    return sha256_path(Path(value)), Path(value).stat().st_size


def zip_time(epoch: int) -> tuple:
    t = time.gmtime(epoch)
    stamp = (t.tm_year, t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec - t.tm_sec % 2)
    return max(stamp, ZIP_EPOCH)


STORED = (".whl", ".zip", ".png", ".jpg", ".gz", ".pt", ".exe", ".dll", ".onnx")


def write_zip(target: Path, root: str, entries: dict, when: tuple) -> str:
    """Writes the zip (entries are bytes or file paths, streamed) and returns its SHA-256."""
    tmp = target.with_name(target.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as zf:
        for name in sorted(entries):
            value, mode = entries[name]
            info = zipfile.ZipInfo(f"{root}/{name}", date_time=when)
            info.create_system = 3  # the same on every OS, so the permissions below are read the same way
            info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
            already = name.lower().endswith(STORED)
            info.compress_type = zipfile.ZIP_STORED if already else zipfile.ZIP_DEFLATED
            if isinstance(value, bytes):
                zf.writestr(info, value, compresslevel=None if already else 9)
            else:
                if not already:  # the level for open("w"): compress_level from Python 3.13, _compresslevel before
                    setattr(info, "compress_level" if hasattr(info, "compress_level") else "_compresslevel", 9)
                size = Path(value).stat().st_size
                info.file_size = size
                with open(value, "rb") as src, zf.open(info, "w", force_zip64=size > (1 << 30)) as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, target)
    return sha256_path(target)


# ---------------------------------------------------------------------------------------------- build


def build(repo: Path, out_dir: Path, commit: str = "HEAD", wheelhouse: dict[str, Path] | None = None,
          weights: Path | None = None, python_installer: Path | None = None, inference="build",
          forbid: list[str] | None = None, log=print) -> dict:
    """Builds the bundle; returns {'zip', 'sha256', 'bundle'}.

    wheelhouse: {variant: folder of that variant's wheels} (download_wheels fills one). inference: "build" (dotnet
    publish of the commit), a folder holding a finished publish, or None to leave the service out.
    """
    repo = Path(git(Path(repo), "rev-parse", "--show-toplevel"))
    check_clean(repo)
    full, when_epoch, files = read_commit(repo, commit)
    words = personal_words(forbid or [])
    bad = scan({p: d for p, (d, _) in files.items()}, words)
    if bad:
        raise BundleError("personal names or paths found; remove them from the commit first:\n  " + "\n  ".join(bad))
    version = version_of(files)
    pins = installer_pins(files)
    entries: dict = dict(files)
    if "docs/INSTALL-WINDOWS.md" in files:
        entries["INSTALL-WINDOWS.md"] = files["docs/INSTALL-WINDOWS.md"]
    contents = ["code"]

    infer_facts = None
    with tempfile.TemporaryDirectory(prefix="dys-bundle-") as tmp:
        if inference == "build":
            publish, infer_facts = publish_inference(repo, full, Path(tmp), log=log)
        elif inference is not None:
            folder = Path(inference)
            if not (folder / "DefectYolo.Inference.exe").is_file():
                raise BundleError(f"{folder} holds no DefectYolo.Inference.exe")
            publish = {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*")) if p.is_file()}
            infer_facts = {"built": False, "from": "a given publish folder", "runtimeIdentifier": "win-x64"}
        else:
            publish = {}
        if publish:
            bad = scan({f"inference/{k}": v.read_bytes() for k, v in publish.items()}, words, binary=True)
            if bad:
                raise BundleError("personal names or paths found in the inference build:\n  " + "\n  ".join(bad))
            for rel, path in publish.items():
                entries[f"inference/{rel}"] = (path, 0o755 if rel.lower().endswith(".exe") else 0o644)
            contents.append("inference")

        wheels: dict[str, list[dict]] = {}
        for variant, folder in sorted((wheelhouse or {}).items()):
            if variant not in VARIANTS:
                raise BundleError(f"unknown PyTorch variant {variant}; use one of {', '.join(VARIANTS)}")
            listed = []
            for w in check_wheelhouse(Path(folder), lock_pins(files, variant), variant):
                entry, licences = wheel_info(w)
                listed.append(entry)
                entries[f"wheels/{variant}/{w.name}"] = (w, 0o644)
                for name, data in licences.items():
                    entries[f"licenses/{name}"] = (data, 0o644)
            wheels[variant] = listed
            contents.append(f"wheels:{variant}")

        weight_files = []
        if weights is not None:
            for path in sorted(Path(weights).glob("*.pt"), key=lambda p: p.name):
                want = pins["weights"].get(path.name)
                if want is None:
                    log(f"weights: {path.name} is not pinned by the installer; left out")
                    continue
                got = sha256_path(path)
                if got != want:
                    raise BundleError(f"weights: {path.name} has SHA-256 {got}, not the pinned {want}")
                entries[f"weights/{path.name}"] = (path, 0o644)
                weight_files.append(path.name)
            if not weight_files:
                raise BundleError(f"no pinned weights in {Path(weights).name}")
            contents.append("weights")

        python_file = None
        if python_installer is not None:
            path = Path(python_installer)
            if not re.fullmatch(r"python-3\.11\.\d+-amd64\.exe", path.name):
                raise BundleError(f"{path.name} is not a python-3.11.x-amd64.exe installer")
            if pins["python"] and path.name == pins["python"][0] and sha256_path(path) != pins["python"][1]:
                raise BundleError(f"{path.name} does not have the installer's pinned SHA-256 {pins['python'][1]}")
            entries[f"python/{path.name}"] = (path, 0o755)
            python_file = path.name
            contents.append("python")

        components = list(THIRD_PARTY)
        if weight_files:
            components.append({"name": "Ultralytics YOLO base weights (weights/)", "distribution": None,
                               "license": "AGPL-3.0", "url": "https://github.com/ultralytics/assets/releases"})
        if python_file:
            components.append({"name": f"Python installer (python/{python_file})", "distribution": None,
                               "license": "PSF-2.0", "url": "https://www.python.org/downloads/windows/"})
        notices = {"format": "dys-notices-1", "project": {"name": NAME, "license": "AGPL-3.0", "file": "LICENSE"},
                   "components": components, "wheels": wheels,
                   "note": "trainer/requirements/ holds the exact version of every Python package per PyTorch variant."}
        entries["notices.json"] = (json.dumps(notices, indent=2, ensure_ascii=False).encode("utf-8") + b"\n", 0o644)

        commit_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when_epoch))
        listing = []
        for p in sorted(entries):
            sha, size = entry_sha(entries[p][0])
            listing.append({"path": p, "sha256": sha, "sizeBytes": size})
        bundle = {
            "format": BUNDLE_FORMAT, "name": NAME, "version": version, "commit": full, "commitTimeUtc": commit_utc,
            "python": "3.11", "contents": contents, "inference": infer_facts,
            "wheels": {v: [w["file"] for w in ws] for v, ws in wheels.items()}, "weights": weight_files,
            "pythonInstaller": python_file, "files": listing,
        }
        entries["bundle.json"] = (json.dumps(bundle, indent=2, ensure_ascii=False).encode("utf-8") + b"\n", 0o644)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        root = f"{NAME}-{version}"
        suffix = "".join(f"-{v}" for v in sorted(wheels)) + ("-weights" if weight_files else "") + \
            ("-python" if python_file else "") + ("" if publish else "-noinference")
        target = out_dir / f"{root}-{full[:12]}{suffix}.zip"
        digest = write_zip(target, root, entries, zip_time(when_epoch))
    (out_dir / (target.name + ".sha256")).write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    log(f"{target.name}: {len(entries)} files, {target.stat().st_size / 1e6:.1f} MB, sha256 {digest}")
    return {"zip": target, "sha256": digest, "bundle": bundle}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the offline bundle for a site PC from a git commit.")
    p.add_argument("--out", required=True, help="folder for the zip and its .sha256")
    p.add_argument("--commit", default="HEAD", help="commit to bundle (default HEAD)")
    p.add_argument("--repo", default=str(Path(__file__).resolve().parent), help="a folder inside the repository")
    p.add_argument("--wheelhouse", action="append", default=[], choices=VARIANTS,
                   help="carry every wheel of this PyTorch variant's lock (pip download, cp311 win_amd64); repeatable")
    p.add_argument("--wheel-cache", help="folder for downloaded wheels, reused between builds (default "
                                         "<out>/wheel-cache)")
    p.add_argument("--weights", help="folder with Ultralytics base weights to carry (checked against the pins)")
    p.add_argument("--python-installer", help="a python-3.11.x-amd64.exe to carry")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--no-inference", action="store_true", help="leave the inference service out")
    group.add_argument("--inference-dir", help="carry this finished inference publish instead of building one")
    p.add_argument("--forbid", action="append", default=[], help="a word no file may contain (repeatable)")
    a = p.parse_args(argv)
    try:
        repo = Path(git(Path(a.repo), "rev-parse", "--show-toplevel"))
        check_clean(repo)
        houses = {}
        if a.wheelhouse:
            _, _, files = read_commit(repo, a.commit)
            cache = Path(a.wheel_cache) if a.wheel_cache else Path(a.out) / "wheel-cache"
            for variant in dict.fromkeys(a.wheelhouse):
                houses[variant] = download_wheels(variant, lock_pins(files, variant), cache)
        inference = None if a.no_inference else (Path(a.inference_dir) if a.inference_dir else "build")
        build(repo, Path(a.out), a.commit, houses, Path(a.weights) if a.weights else None,
              Path(a.python_installer) if a.python_installer else None, inference, a.forbid)
    except BundleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
