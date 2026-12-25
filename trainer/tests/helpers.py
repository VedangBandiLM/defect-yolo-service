"""Shared test helpers: temporary folders, paths and the weights folder for end-to-end tests."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

TRAINER_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = TRAINER_DIR.parent
GOLDEN_SPLIT = REPO_DIR / "spec" / "golden" / "split-golden.json"


def temp_dir(prefix: str = "dys-test-") -> Path:
    base = os.environ.get("DYS_TEST_TMP")
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base or None))


def remove(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def weights_dir() -> Path | None:
    """The folder with base weights for end-to-end tests: $DYS_TEST_WEIGHTS or $DYS_WEIGHTS_DIR."""
    value = os.environ.get("DYS_TEST_WEIGHTS") or os.environ.get("DYS_WEIGHTS_DIR")
    return Path(value) if value and Path(value).is_dir() else None
