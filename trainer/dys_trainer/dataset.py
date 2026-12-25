"""Reading and checking a dataset version folder (docs/CONTRACT.md, section 1).

    <dataset>/dataset.json
    <dataset>/images/<file>       PNG, JPEG or BMP
    <dataset>/masks/<file>.png    optional: 0 = background, k = class index + 1, 255 = ignore

The reader checks everything before training starts and fails with the names of the items at fault.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .common import ordinal_key, sha256_bytes, sha256_file
from .split import SPLITS, TEST, TRAIN, VAL, assign, bucket_from_hex

DATASET_FORMAT = "dys-dataset-1"
RULE_GIVEN = "given"
RULE_FILE_HASH = "file-hash-1"
TASKS = ("classify", "segment", "detect")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
MAX_LISTED = 40


class DatasetError(Exception):
    """A dataset problem that stops the job. `problems` names the items or fields at fault."""

    def __init__(self, message: str, problems: list[str] | None = None, code: str = "dataset_invalid"):
        self.message = message
        self.problems = list(problems or [])
        self.code = code
        text = message
        if self.problems:
            shown = self.problems[:MAX_LISTED]
            text += "\n- " + "\n- ".join(shown)
            if len(self.problems) > MAX_LISTED:
                text += f"\n- ... and {len(self.problems) - MAX_LISTED} more"
        super().__init__(text)


@dataclass
class DsClass:
    index: int
    name: str
    classification_only: bool = False


@dataclass
class DsItem:
    position: int
    id: str
    file: str
    name: str
    sha256: str
    cls: str
    class_index: int
    given_split: str | None = None
    group: str | None = None
    mask: str | None = None
    split: str | None = None
    path: Path | None = None
    mask_path: Path | None = None

    def label(self) -> str:
        return f"item {self.id} ({self.name})"


@dataclass
class Dataset:
    root: Path
    json_sha256: str
    name: str
    version: int
    created_utc: str | None
    classes: list[DsClass]
    rule: str
    test_percent: float
    val_percent: float
    min_images_to_test: int
    items: list[DsItem]
    warnings: list[str] = field(default_factory=list)
    skipped: dict = field(default_factory=lambda: {"noMask": 0, "classificationOnly": 0})

    def class_by_name(self, name: str) -> DsClass:
        return next(c for c in self.classes if c.name == name)

    def job_classes(self, task: str) -> list[DsClass]:
        """The classes the model learns, in model index order: classification all, segment and detect the
        classes that are not classificationOnly, in index order."""
        if task == "classify":
            return list(self.classes)
        return [c for c in self.classes if not c.classification_only]

    def job_items(self, task: str) -> list[DsItem]:
        if task == "classify":
            return list(self.items)
        keep = {c.name for c in self.job_classes(task)}
        return [i for i in self.items if i.mask and i.cls in keep]

    @staticmethod
    def counts(items: list[DsItem]) -> dict:
        return {s: sum(1 for i in items if i.split == s) for s in SPLITS}

    @staticmethod
    def split_id(items: list[DsItem]) -> str:
        """SHA-256 over the sorted 'id:split' lines, as the proof of concept computes its split id."""
        lines = sorted((f"{i.id}:{i.split}" for i in items if i.split), key=ordinal_key)
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) and math.isfinite(v)


def _relative_inside(root: Path, rel: str) -> Path | None:
    """The absolute path of a relative path inside root, or None when it is absolute or leaves the folder."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    norm = rel.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) or norm.startswith("//"):
        return None
    parts = PurePosixPath(norm).parts
    if any(p == ".." for p in parts):
        return None
    full = (root / Path(*parts)).resolve()
    try:
        full.relative_to(root.resolve())
    except ValueError:
        return None
    return full


def load_dataset(root, expected_sha256: str | None = None, task: str | None = None,
                 verify_files: bool = True) -> Dataset:
    """Reads, checks and splits a dataset version folder. Raises DatasetError naming what is wrong.

    `task` limits the checks that only matter for one task (masks are checked for segment and detect).
    """
    root = Path(root)
    path = root / "dataset.json"
    if not path.is_file():
        raise DatasetError(f"dataset.json not found in the dataset folder {root.name}", code="dataset_missing")
    raw = path.read_bytes()
    json_sha = sha256_bytes(raw)
    if expected_sha256 is not None and expected_sha256.lower() != json_sha:
        raise DatasetError(f"dataset.sha256 {expected_sha256} does not match the SHA-256 of dataset.json ({json_sha}); "
                           "the dataset changed after the job was requested", code="dataset_changed")
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"dataset.json is not valid UTF-8 JSON: {exc}")
    if not isinstance(doc, dict):
        raise DatasetError("dataset.json must hold a JSON object")

    problems: list[str] = []
    if doc.get("format") != DATASET_FORMAT:
        raise DatasetError(f"dataset.json: format must be \"{DATASET_FORMAT}\", not {json.dumps(doc.get('format'))}")
    name = doc.get("name")
    if not isinstance(name, str) or not name.strip():
        problems.append("name: a non-empty string is needed")
    version = doc.get("version")
    if not _is_int(version):
        problems.append("version: a whole number is needed")
    created = doc.get("createdUtc")
    if created is not None and not isinstance(created, str):
        problems.append("createdUtc: a string is needed")

    classes = _read_classes(doc.get("classes"), problems)
    rule, test_pct, val_pct, min_test = _read_split(doc.get("split"), problems)
    if problems:
        raise DatasetError("dataset.json has errors:", problems)

    items = _read_items(root, doc.get("items"), classes, rule, problems)
    if problems:
        raise DatasetError("dataset.json has item errors:", problems)

    ds = Dataset(root=root, json_sha256=json_sha, name=name, version=version, created_utc=created, classes=classes,
                 rule=rule, test_percent=test_pct, val_percent=val_pct, min_images_to_test=min_test, items=items)

    if verify_files:
        _verify_files(ds)
    _compute_split(ds)
    if task in ("segment", "detect"):
        _check_masks(ds, task)
    _check_job(ds, task or "classify")
    _duplicate_warnings(ds)
    return ds


def _read_classes(value, problems: list[str]) -> list[DsClass]:
    if not isinstance(value, list) or not value:
        problems.append("classes: a non-empty list is needed")
        return []
    classes = []
    for k, c in enumerate(value):
        if not isinstance(c, dict):
            problems.append(f"classes[{k}]: an object is needed")
            continue
        idx, nm, only = c.get("index"), c.get("name"), c.get("classificationOnly", False)
        if not _is_int(idx):
            problems.append(f"classes[{k}].index: a whole number is needed")
            continue
        if not isinstance(nm, str) or not nm.strip():
            problems.append(f"classes[{k}].name: a non-empty string is needed")
            continue
        if not isinstance(only, bool):
            problems.append(f"classes[{k}].classificationOnly: true or false is needed")
            continue
        classes.append(DsClass(idx, nm, only))
    if problems:
        return classes
    classes.sort(key=lambda c: c.index)
    indexes = [c.index for c in classes]
    if indexes != list(range(len(classes))):
        problems.append(f"classes: indexes must run from 0 to {len(classes) - 1} with no gaps or repeats; found {indexes}")
    seen = set()
    for c in classes:
        if c.name in seen:
            problems.append(f"classes: the name {json.dumps(c.name)} is used twice")
        seen.add(c.name)
    if len(classes) > 254:
        problems.append("classes: at most 254 classes fit an 8-bit mask")
    return classes


def _read_split(value, problems: list[str]):
    if not isinstance(value, dict):
        problems.append("split: an object with rule is needed")
        return None, 0, 0, 0
    rule = value.get("rule")
    if rule not in (RULE_GIVEN, RULE_FILE_HASH):
        problems.append(f"split.rule: \"{RULE_GIVEN}\" or \"{RULE_FILE_HASH}\" is needed, not {json.dumps(rule)}")
        return rule, 0, 0, 0
    if rule == RULE_GIVEN:
        return rule, 0, 0, 0
    test_pct, val_pct, min_test = value.get("testPercent"), value.get("valPercent"), value.get("minImagesToTest")
    ok = True
    for fname, v in (("testPercent", test_pct), ("valPercent", val_pct)):
        if not _is_number(v) or v < 0:
            problems.append(f"split.{fname}: a number from 0 is needed")
            ok = False
    if not _is_int(min_test) or min_test < 0:
        problems.append("split.minImagesToTest: a whole number from 0 is needed")
        ok = False
    if ok and test_pct + val_pct >= 100:
        problems.append("split: testPercent + valPercent must be below 100")
    return rule, test_pct if ok else 0, val_pct if ok else 0, min_test if ok else 0


def _read_items(root: Path, value, classes: list[DsClass], rule: str, problems: list[str]) -> list[DsItem]:
    if not isinstance(value, list) or not value:
        problems.append("items: a non-empty list is needed")
        return []
    by_name = {c.name: c for c in classes}
    items: list[DsItem] = []
    ids = set()
    for k, it in enumerate(value):
        if not isinstance(it, dict):
            problems.append(f"items[{k}]: an object is needed")
            continue
        iid = it.get("id")
        if not isinstance(iid, str) or not iid:
            problems.append(f"items[{k}].id: a non-empty string is needed")
            continue
        label = f"item {iid}"
        nm = it.get("name")
        if not isinstance(nm, str) or not nm:
            problems.append(f"{label}: name must be a non-empty string")
            continue
        label = f"item {iid} ({nm})"
        if iid in ids:
            problems.append(f"{label}: the id is used twice")
            continue
        ids.add(iid)
        rel = it.get("file")
        full = _relative_inside(root, rel)
        if full is None:
            problems.append(f"{label}: file {json.dumps(rel)} must be a relative path inside the dataset folder")
            continue
        sha = it.get("sha256")
        if not isinstance(sha, str) or not _HEX64.match(sha):
            problems.append(f"{label}: sha256 must be 64 lower-case hex digits")
            continue
        cls = it.get("class")
        if cls not in by_name:
            problems.append(f"{label}: class {json.dumps(cls)} is not in classes")
            continue
        split = it.get("split")
        if split is not None and split not in SPLITS:
            problems.append(f"{label}: split must be train, val or test, not {json.dumps(split)}")
            continue
        if rule == RULE_GIVEN and split is None:
            problems.append(f"{label}: split is needed with the rule \"given\"")
            continue
        group = it.get("group")
        if group is not None and not isinstance(group, str):
            problems.append(f"{label}: group must be a string")
            continue
        mask = it.get("mask")
        mask_full = None
        if mask is not None:
            mask_full = _relative_inside(root, mask)
            if mask_full is None:
                problems.append(f"{label}: mask {json.dumps(mask)} must be a relative path inside the dataset folder")
                continue
        items.append(DsItem(position=len(items), id=iid, file=rel, name=nm, sha256=sha, cls=cls,
                            class_index=by_name[cls].index, given_split=split, group=group, mask=mask,
                            path=full, mask_path=mask_full))
    return items


def _verify_files(ds: Dataset) -> None:
    problems = []
    hashes: dict[Path, str] = {}
    for it in ds.items:
        if not it.path.is_file():
            problems.append(f"{it.label()}: file {it.file} not found")
            continue
        if it.mask_path is not None and not it.mask_path.is_file():
            problems.append(f"{it.label()}: mask {it.mask} not found")
        if it.path not in hashes:
            hashes[it.path] = sha256_file(it.path)
        if hashes[it.path] != it.sha256:
            problems.append(f"{it.label()}: the SHA-256 of {it.file} is {hashes[it.path]}, dataset.json says {it.sha256}")
    if problems:
        raise DatasetError("dataset files are missing or changed:", problems, code="dataset_files")


def _compute_split(ds: Dataset) -> None:
    if ds.rule == RULE_GIVEN:
        for it in ds.items:
            it.split = it.given_split
        return
    by_class: dict[str, list[DsItem]] = defaultdict(list)
    for it in ds.items:
        by_class[it.cls].append(it)
    disagree = []
    for cls in sorted(by_class, key=lambda n: ds.class_by_name(n).index):
        members = sorted(by_class[cls], key=lambda i: (ordinal_key(i.name), ordinal_key(i.id)))
        sets = assign([bucket_from_hex(i.sha256) for i in members], ds.test_percent, ds.val_percent,
                      ds.min_images_to_test)
        for it, s in zip(members, sets):
            it.split = s
            if it.given_split is not None and it.given_split != s:
                disagree.append(f"{it.label()}: carries split {it.given_split}, the rule {RULE_FILE_HASH} gives {s}")
    if disagree:
        raise DatasetError(f"items disagree with the {RULE_FILE_HASH} split:", disagree, code="split_mismatch")


def _check_masks(ds: Dataset, task: str) -> None:
    from .imageio import image_size, read_mask

    import numpy as np

    classes = ds.job_classes(task)
    allowed = {0, 255} | {c.index + 1 for c in classes}
    only = {c.index + 1: c.name for c in ds.classes if c.classification_only}
    k = len(ds.classes)
    problems = []
    for it in ds.job_items(task):
        try:
            mask = read_mask(it.mask_path)
            w, h = image_size(it.path)
        except Exception as exc:
            problems.append(f"{it.label()}: {exc}")
            continue
        if mask.shape != (h, w):
            problems.append(f"{it.label()}: mask {it.mask} is {mask.shape[1]}x{mask.shape[0]}, the image is {w}x{h}")
            continue
        values = set(int(v) for v in np.unique(mask))
        bad = sorted(values - allowed)
        if bad:
            words = []
            for v in bad:
                if v in only:
                    words.append(f"{v} ({only[v]} is classificationOnly)")
                elif v > k:
                    words.append(f"{v} (no class has index {v - 1})")
                else:
                    words.append(str(v))
            problems.append(f"{it.label()}: mask {it.mask} has values {', '.join(words)}; "
                            f"allowed are 0, 255 and the class index + 1 of a {task} class")
    if problems:
        raise DatasetError("masks have errors:", problems, code="dataset_masks")


def _check_job(ds: Dataset, task: str) -> None:
    classes = ds.job_classes(task)
    if task == "classify" and len(classes) < 2:
        raise DatasetError("classification needs at least two classes", code="dataset_classes")
    if not classes:
        raise DatasetError(f"every class is classificationOnly: nothing to {task}", code="dataset_classes")
    items = ds.job_items(task)
    if not items:
        raise DatasetError(f"no item has a mask: {task} uses only items with masks", code="dataset_masks")
    train = defaultdict(int)
    for it in items:
        if it.split == TRAIN:
            train[it.cls] += 1
    missing = [c.name for c in classes if train[c.name] == 0]
    if missing:
        what = "" if task == "classify" else " with a mask"
        raise DatasetError(f"classes with no train item{what}: {', '.join(missing)}", missing, code="dataset_classes")
    if task != "classify":
        skipped_no_mask = sum(1 for i in ds.items if not i.mask and not ds.class_by_name(i.cls).classification_only)
        skipped_only = sum(1 for i in ds.items if ds.class_by_name(i.cls).classification_only)
        ds.skipped = {"noMask": skipped_no_mask, "classificationOnly": skipped_only}
        if skipped_no_mask:
            ds.warnings.append(f"{skipped_no_mask} item(s) have no mask and were skipped: {task} uses only items with masks.")
        if skipped_only:
            ds.warnings.append(f"{skipped_only} item(s) of classificationOnly classes were skipped.")


def _duplicate_warnings(ds: Dataset) -> None:
    by_sha: dict[str, list[DsItem]] = defaultdict(list)
    for it in ds.items:
        by_sha[it.sha256].append(it)
    pairs = []
    for group in by_sha.values():
        if len({i.cls for i in group}) < 2:
            continue
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                if group[a].cls != group[b].cls:
                    pairs.append(f"{group[a].id} ({group[a].cls}) and {group[b].id} ({group[b].cls})")
    if pairs:
        shown = pairs[:20]
        more = f" and {len(pairs) - 20} more" if len(pairs) > 20 else ""
        ds.warnings.append("The same bytes appear in two classes; each copy counts: " + "; ".join(shown) + more + ".")


def safe_file_stem(text: str) -> str:
    """A file-name-safe form of an item id: letters, digits, '.', '_' and '-' kept, the rest '_'."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", text).strip(".")
    return stem or "item"


__all__ = ["Dataset", "DatasetError", "DsClass", "DsItem", "load_dataset", "safe_file_stem", "TRAIN", "VAL", "TEST",
           "TASKS"]
