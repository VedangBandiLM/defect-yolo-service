"""Readiness: whether this machine can train now (docs/CONTRACT.md, section 2, "Readiness").

One set of checks serves both `python -m dys_trainer doctor` and the service's `GET /v1/health`, so the two always
agree:

- the Python version (a warning when it is not 3.11);
- the installed packages against the lock of the PyTorch variant that is installed (`packages`);
- PyTorch and ONNX Runtime import (`torch`, `onnxruntime`), checked in a child process with a timeout, together with
  the GPU check of `common.cuda_usable`;
- the GPU: with requireGpu, a GPU that PyTorch cannot use makes the machine not ready (`gpu_required`); without it,
  that is a warning and jobs run on the CPU;
- the base weights (`weights_missing` when there are none at all, a warning when some are missing);
- the data root: writable, with at least 5 GB free (`data_root`).

The GPU's name, capability and driver come from PyTorch and from `nvidia-smi` when it is installed.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

from .common import utc_now

OK, WARN, FAIL = "ok", "warn", "fail"
MIN_FREE_GB = 5.0
PROBE_TIMEOUT = 180.0
SMI_TIMEOUT = 20.0
VARIANTS = ("cu124", "cu128", "cpu")
VARIANT_FILE = "torch-variant.txt"  # written by the installer next to requirements/


def trainer_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def check(status: str, name: str, message: str, code: str | None = None) -> dict:
    return {"status": status, "check": name, "code": code, "message": message}


# ---------------------------------------------------------------------------------------------- packages


def read_lock(path: Path, seen: set | None = None) -> dict[str, str]:
    """`name -> version` of every `name==version` line, following `-r other.txt` includes."""
    seen = seen if seen is not None else set()
    path = Path(path).resolve()
    if path in seen or not path.is_file():
        return {}
    seen.add(path)
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^(?:-r|--requirement)\s*(\S+)$", line)
        if m:
            pins.update(read_lock(path.parent / m.group(1), seen))
            continue
        if "==" in line and not line.startswith("-"):
            name, version = line.split("==", 1)
            pins[normal_name(name)] = version.split(";", 1)[0].split()[0].strip()
    return pins


def normal_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def direct_names(trainer: Path | None = None) -> list[str]:
    """The trainer's direct dependencies: the names in requirements.txt."""
    return list(read_lock((trainer or trainer_dir()) / "requirements.txt"))


def installed_variant(trainer: Path | None = None, torch_version: str | None = None) -> tuple[str | None, str]:
    """(variant, where it came from): $DYS_TORCH_VARIANT, the installer's record, or the installed torch build."""
    trainer = trainer or trainer_dir()
    value = os.environ.get("DYS_TORCH_VARIANT", "").strip().lower()
    if value:
        return (value if value in VARIANTS else None), f"DYS_TORCH_VARIANT={value}"
    record = trainer / VARIANT_FILE
    if record.is_file():
        value = record.read_text(encoding="utf-8").strip().lower()
        return (value if value in VARIANTS else None), f"{VARIANT_FILE} says {value or '(empty)'}"
    if torch_version is None:
        torch_version = installed_version("torch")
    if torch_version and "+" in torch_version:
        label = torch_version.split("+", 1)[1].lower()
        if label in VARIANTS:
            return label, f"the installed torch {torch_version}"
    return None, "no installer record and no build label on the installed torch"


def installed_version(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_packages(trainer: Path | None = None, version_of: Callable[[str], str | None] = installed_version) -> list:
    """The direct dependencies must match the variant's lock exactly (a problem otherwise); every other locked package
    is compared too, and a difference there is a warning."""
    trainer = trainer or trainer_dir()
    variant, source = installed_variant(trainer, version_of("torch"))
    lock_file = trainer / "requirements" / f"{variant}.txt" if variant else None
    if variant is None and source.startswith((VARIANT_FILE, "DYS_TORCH_VARIANT")):
        return [check(FAIL, "packages", f"The PyTorch variant is unknown ({source}); it must be one of "
                                        f"{', '.join(VARIANTS)}. Run the installer again.", "packages")]
    if lock_file is not None and lock_file.is_file():
        pins = read_lock(lock_file)
        label = f"the {variant} lock ({source})"
    else:
        pins = read_lock(trainer / "requirements.txt")
        label = "requirements.txt"
    direct = set(direct_names(trainer)) or set(pins)
    out = [check(OK, "PyTorch variant", f"{variant or 'not known'}: checking against {label}")]
    others = []
    for name, want in sorted(pins.items()):
        have = version_of(name)
        if name in direct:
            if have is None:
                out.append(check(FAIL, f"package {name}", f"{name} is not installed; {label} pins {want}.",
                                 "packages"))
            elif not same_version(have, want):
                out.append(check(FAIL, f"package {name}", f"{name} {have} is installed, but {label} pins {want}.",
                                 "packages"))
            else:
                out.append(check(OK, f"package {name}", have))
        elif have is None or not same_version(have, want):
            others.append(f"{name} {have or 'missing'} (pinned {want})")
    if others:
        out.append(check(WARN, "other packages", "Not as tested: " + ", ".join(others) + ".", "packages_other"))
    return out


def same_version(have: str, want: str) -> bool:
    """A pin with a build label (2.6.0+cu124) must match exactly; one without ignores the installed label."""
    if "+" in want:
        return have.lower() == want.lower()
    return have.split("+", 1)[0] == want


# ---------------------------------------------------------------------------------------------- probes


def probe_environment(timeout: float = PROBE_TIMEOUT) -> dict:
    """`python -m dys_trainer probe-device` in a child process, so a hung driver cannot block the caller."""
    try:
        r = subprocess.run([sys.executable, "-m", "dys_trainer", "probe-device"], capture_output=True, text=True,
                           timeout=timeout, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                           cwd=str(trainer_dir()), encoding="utf-8", errors="replace")
        line = [x for x in (r.stdout or "").splitlines() if x.startswith("{")]
        if not line:
            return {"cudaAvailable": False, "usable": False, "gpu": None, "probeFailed": True,
                    "reason": f"the PyTorch check failed: {' '.join((r.stderr or '').split())[-300:]}"}
        return json.loads(line[-1])
    except subprocess.TimeoutExpired:
        return {"cudaAvailable": False, "usable": False, "gpu": None, "probeFailed": True,
                "reason": f"the PyTorch and GPU check did not finish within {timeout:g} s (a hung GPU driver?)"}


def find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        for base in (os.environ.get("SystemRoot", r"C:\Windows") + r"\System32",
                     os.environ.get("ProgramFiles", r"C:\Program Files") + r"\NVIDIA Corporation\NVSMI"):
            candidate = Path(base) / "nvidia-smi.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def parse_nvidia_smi(output: str, returncode: int) -> dict:
    """`nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader` -> {status, gpus, message}.

    status: ok, nodevice ("No devices were found"), lost ("GPU is lost", needs a reboot), nodriver (cannot talk to
    the driver) or error.
    """
    text = (output or "").strip()
    low = text.lower()
    if "gpu is lost" in low:
        return {"status": "lost", "gpus": [], "message": "nvidia-smi says the GPU is lost; reboot the PC to recover it"}
    if "no devices were found" in low:
        return {"status": "nodevice", "gpus": [], "message": "the NVIDIA driver is installed but finds no GPU"}
    if "couldn't communicate with the nvidia driver" in low or "failed to initialize nvml" in low:
        return {"status": "nodriver", "gpus": [], "message": "nvidia-smi cannot talk to the NVIDIA driver: "
                                                             + " ".join(text.split())[:200]}
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and re.fullmatch(r"\d+(\.\d+)+", parts[-2]) and re.fullmatch(r"\d+\.\d+", parts[-1]):
            gpus.append({"name": ", ".join(parts[:-2]), "driver": parts[-2], "capability": parts[-1]})
    if gpus and returncode == 0:
        return {"status": "ok", "gpus": gpus, "message": None}
    return {"status": "error", "gpus": gpus,
            "message": f"nvidia-smi failed (exit code {returncode}): {' '.join(text.split())[:200]}"}


def query_nvidia_smi(timeout: float = SMI_TIMEOUT) -> dict:
    exe = find_nvidia_smi()
    if not exe:
        return {"status": "missing", "gpus": [], "message": "nvidia-smi is not installed (no NVIDIA driver)"}
    try:
        r = subprocess.run([exe, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"status": "error", "gpus": [], "message": f"nvidia-smi did not answer within {timeout:g} s"}
    except OSError as exc:
        return {"status": "error", "gpus": [], "message": f"nvidia-smi could not be run: {exc}"}
    return parse_nvidia_smi((r.stdout or "") + "\n" + (r.stderr or ""), r.returncode)


def gpu_summary(probe: dict, smi: dict) -> dict:
    """The health answer's `gpu` block: PyTorch's view first, nvidia-smi's for what PyTorch could not tell."""
    first = (smi.get("gpus") or [None])[0] or {}
    return {
        "usable": bool(probe.get("usable")),
        "name": probe.get("gpu") or first.get("name"),
        "capability": probe.get("capability") or first.get("capability"),
        "driver": first.get("driver"),
        "torchCuda": probe.get("torchCuda"),
        "reason": None if probe.get("usable") else (probe.get("reason") or "not checked"),
    }


# ---------------------------------------------------------------------------------------------- the checks


def check_python() -> list:
    good = sys.version_info[:2] == (3, 11)
    return [check(OK if good else WARN, "Python",
                  f"{platform.python_version()} ({'as pinned' if good else 'tested with 3.11'})",
                  None if good else "python")]


def check_runtime(probe: dict) -> list:
    out = []
    if probe.get("probeFailed"):
        return [check(FAIL, "PyTorch", f"PyTorch could not be checked: {probe.get('reason')}", "torch")]
    if probe.get("torchError"):
        out.append(check(FAIL, "PyTorch", f"PyTorch cannot be imported: {probe['torchError']}", "torch"))
    elif probe.get("torch"):
        out.append(check(OK, "PyTorch", f"torch {probe['torch']}, CUDA build {probe.get('torchCuda') or 'none'}"))
    if probe.get("onnxruntimeError"):
        out.append(check(FAIL, "ONNX Runtime", f"ONNX Runtime cannot be imported: {probe['onnxruntimeError']}",
                         "onnxruntime"))
    elif probe.get("onnxruntime"):
        providers = probe.get("onnxruntimeProviders") or []
        if "CPUExecutionProvider" in providers:
            out.append(check(OK, "ONNX Runtime", f"{probe['onnxruntime']}, providers {', '.join(providers)}"))
        else:
            out.append(check(FAIL, "ONNX Runtime", f"ONNX Runtime {probe['onnxruntime']} has no CPU execution "
                                                   f"provider (it has {', '.join(providers) or 'none'})",
                             "onnxruntime"))
    return out


def check_gpu(gpu: dict, smi: dict, require_gpu: bool) -> list:
    """One line for nvidia-smi (information; a warning when it reports a fault) and one for the GPU check, which is
    the problem `gpu_required` when a GPU is required and PyTorch cannot use it."""
    name = gpu.get("name") or "the GPU"
    status = smi.get("status")
    if status == "ok":
        g = smi["gpus"][0]
        more = f" (and {len(smi['gpus']) - 1} more)" if len(smi["gpus"]) > 1 else ""
        smi_line = check(OK, "nvidia-smi", f"{g['name']}{more}, driver {g['driver']}, compute capability "
                                           f"{g['capability']}")
    elif status == "missing" and not require_gpu:
        smi_line = check(OK, "nvidia-smi", "not installed (no NVIDIA driver); fine for training on the CPU")
    else:
        smi_line = check(WARN, "nvidia-smi", smi.get("message") or "not checked", "nvidia_smi")
    if gpu.get("usable"):
        return [smi_line, check(OK, "GPU", f"{name} (compute capability {gpu.get('capability')}) passes the check: "
                                           "a CUDA tensor and a matrix product work")]
    reason = gpu.get("reason") or "not checked"
    hint = ""
    if smi.get("status") == "ok" and gpu.get("torchCuda") in (None, "", "none"):
        hint = f" nvidia-smi sees {smi['gpus'][0]['name']}, but the installed PyTorch is the CPU build: run the " \
               "installer again with -Torch auto."
    elif status == "lost":
        hint = " Reboot the PC: the driver reports the GPU as lost."
    elif status == "missing":
        hint = " No NVIDIA driver is installed (nvidia-smi is missing)."
    elif status == "nodevice":
        hint = " The NVIDIA driver finds no GPU."
    if require_gpu:
        return [smi_line, check(FAIL, "GPU", f"A GPU is required here, but PyTorch cannot use it: {reason}.{hint}",
                                "gpu_required")]
    return [smi_line, check(WARN, "GPU", f"No usable GPU, so jobs run on the CPU: {reason}.{hint}", "gpu")]


def check_weights(weights_dir: Path) -> list:
    from .settings import BASE_MODELS

    weights_dir = Path(weights_dir)
    if not weights_dir.is_dir():
        return [check(FAIL, "weights", f"The weights folder {weights_dir} does not exist, so no base model can be "
                                       "trained.", "weights_missing")]
    found, missing, out = [], [], []
    for task, names in BASE_MODELS.items():
        here = [n for n in names if (weights_dir / n).is_file()]
        found += here
        missing += [n for n in names if n not in here]
        if here:
            out.append(check(OK, f"weights for {task}", ", ".join(here)))
        else:
            out.append(check(WARN, f"weights for {task}", f"No base weights for {task} in {weights_dir}: {task} jobs "
                                                          "cannot start.", "weights_partial"))
    if not found:
        return [check(FAIL, "weights", f"No base weights at all in {weights_dir}; put the Ultralytics .pt files "
                                       "there.", "weights_missing")]
    if missing:
        out.append(check(WARN, "weights", f"Not in the weights folder, so these base models cannot be chosen: "
                                          f"{', '.join(missing)}.", "weights_partial"))
    return out


def check_data_root(data_root: Path, min_free_gb: float = MIN_FREE_GB) -> list:
    data_root = Path(data_root)
    try:
        data_root.mkdir(parents=True, exist_ok=True)
        probe = data_root / f".ready-{os.getpid()}-{threading.get_ident()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return [check(FAIL, "data root", f"The data root {data_root} is not writable: {exc}", "data_root")]
    free = shutil.disk_usage(data_root).free / 2 ** 30
    if free < min_free_gb:
        return [check(FAIL, "data root", f"Only {free:.1f} GB free on the data root's drive ({data_root}); training "
                                         f"needs at least {min_free_gb:g} GB.", "data_root")]
    return [check(OK, "data root", f"{data_root} is writable, {free:.1f} GB free")]


def collect(data_root: Path, weights_dir: Path, require_gpu: bool = False, probe: Callable[[], dict] | None = None,
            smi: Callable[[], dict] | None = None, packages: Callable[[], list] | None = None) -> dict:
    """Runs every check. Returns the health fields plus `checks` (the doctor's lines) and `device` (/v1/info).

    probe, smi and packages default to probe_environment, query_nvidia_smi and check_packages (looked up when
    called, so tests can replace them).
    """
    from . import __version__

    probe_result = (probe or probe_environment)() or {}
    smi_result = (smi or query_nvidia_smi)() or {"status": "missing", "gpus": [], "message": "not checked"}
    packages = packages or check_packages
    gpu = gpu_summary(probe_result, smi_result)
    checks = check_python() + [check(OK, "trainer", __version__)]
    checks += packages()
    checks += check_runtime(probe_result)
    checks += [c for c in check_gpu(gpu, smi_result, require_gpu) if c]
    checks += check_weights(weights_dir)
    checks += check_data_root(data_root)
    problems = [{"code": c["code"], "message": c["message"]} for c in checks if c["status"] == FAIL]
    # one problem per code is enough for a client; the doctor's lines keep every detail
    seen, unique = set(), []
    for p in problems:
        key = (p["code"], p["message"])
        if key not in seen:
            seen.add(key)
            unique.append(p)
    warnings = [{"code": c["code"], "message": c["message"]} for c in checks if c["status"] == WARN]
    return {
        "ready": not unique, "checkedUtc": utc_now(), "requireGpu": bool(require_gpu), "gpu": gpu,
        "problems": unique, "warnings": warnings, "checks": checks,
        "device": {"cudaAvailable": bool(probe_result.get("cudaAvailable")), "usable": gpu["usable"],
                   "reason": gpu["reason"], "gpu": gpu["name"]},
    }


def require_gpu_from_env() -> bool:
    return os.environ.get("DYS_REQUIRE_GPU", "").strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------------------------- the service's state


class Readiness:
    """The service's readiness: the first check runs in the background, later ones on request and before each job.

    A check asked for while another runs waits for that one and shares its result.
    """

    def __init__(self, checker: Callable[[], dict], require_gpu: bool = False, log=None):
        self._checker = checker
        self.require_gpu = bool(require_gpu)
        self._log = log or (lambda m: None)
        self._cond = threading.Condition()
        self._running = False
        self._generation = 0
        self._result: dict | None = None

    def start(self) -> None:
        """Starts a check in the background (marked as running at once, so a run() right after joins it)."""
        with self._cond:
            if self._running:
                return
            self._running = True
        threading.Thread(target=self._execute, name="readiness-check", daemon=True).start()

    def run(self) -> dict:
        """Runs the checks now and returns the result; joins a check that is already running."""
        with self._cond:
            if self._running:
                generation = self._generation
                while self._running and self._generation == generation:
                    self._cond.wait()
                return self._result
            self._running = True
        return self._execute()

    def _execute(self) -> dict:
        try:
            result = self._checker()
        except Exception as exc:  # a broken check must not leave the service "checking" for ever
            result = {"ready": False, "checkedUtc": utc_now(), "requireGpu": self.require_gpu, "gpu": empty_gpu(),
                      "problems": [{"code": "internal", "message": f"The readiness check failed: "
                                                                   f"{type(exc).__name__}: {exc}"}],
                      "warnings": [], "checks": [], "device": None}
        with self._cond:
            self._result = result
            self._running = False
            self._generation += 1
            self._cond.notify_all()
        self._log("readiness: " + ("ready" if result.get("ready") else "not ready: " + "; ".join(
            f"[{p['code']}] {p['message']}" for p in result.get("problems", []))))
        return result

    def wait(self, timeout: float | None = None) -> dict | None:
        """Waits until a check has finished and none is running; returns the latest result (None on timeout)."""
        with self._cond:
            self._cond.wait_for(lambda: self._result is not None and not self._running, timeout)
            return self._result

    @property
    def result(self) -> dict | None:
        return self._result

    def snapshot(self) -> dict:
        """The readiness fields of GET /v1/health."""
        with self._cond:
            result, running = self._result, self._running
        if result is None:
            return {"ready": False, "checking": True, "checkedUtc": None, "requireGpu": self.require_gpu,
                    "gpu": empty_gpu(), "problems": [{"code": "checking", "message": "The readiness check is still "
                                                                                     "running; ask again in a few "
                                                                                     "seconds."}],
                    "warnings": []}
        return {"ready": bool(result.get("ready")), "checking": running, "checkedUtc": result.get("checkedUtc"),
                "requireGpu": self.require_gpu, "gpu": result.get("gpu") or empty_gpu(),
                "problems": list(result.get("problems") or []), "warnings": list(result.get("warnings") or [])}


def empty_gpu() -> dict:
    return {"usable": False, "name": None, "capability": None, "driver": None, "torchCuda": None,
            "reason": "the GPU check is still running"}
