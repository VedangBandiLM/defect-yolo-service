"""The file-hash-1 split rule (docs/CONTRACT.md, section 1).

Each class is split on its own. Its items are sorted by name (ordinal over UTF-16 code units), then by id. Each item
gets a bucket from the first four bytes of its file's SHA-256, and the bucket decides the set. Identical files share a
bucket and so a set, and each copy counts.
"""
from __future__ import annotations

TRAIN, VAL, TEST = "train", "val", "test"
SPLITS = (TRAIN, VAL, TEST)


def bucket(sha256_digest: bytes) -> float:
    """0.00 to 99.99: (little-endian uint32 of the first 4 bytes) % 10000 / 100."""
    return (int.from_bytes(sha256_digest[:4], "little") % 10000) / 100.0


def bucket_from_hex(sha256_hex: str) -> float:
    if not isinstance(sha256_hex, str) or len(sha256_hex) < 8:
        raise ValueError("a SHA-256 hex string is needed")
    return bucket(bytes.fromhex(sha256_hex[:8]))


def assign(buckets: list[float], test_percent: float, val_percent: float, min_images_to_test: int) -> list[str]:
    """The set of each item of one class, in the order given (sorted by name, then id).

    Fewer than max(2, minImagesToTest) items all go to train. Otherwise bucket < test% is test, < test% + val% is
    val, the rest train. If no item landed in test (and test% > 0), the train item with the lowest bucket moves to
    test, else the val item with the lowest bucket. If no item is left in train, the item with the highest bucket
    moves to train. Ties go to the earlier item.
    """
    n = len(buckets)
    sets = [TRAIN] * n
    if n < max(2, min_images_to_test):
        return sets
    for i, b in enumerate(buckets):
        sets[i] = TEST if b < test_percent else VAL if b < test_percent + val_percent else TRAIN

    if test_percent > 0 and TEST not in sets:
        pick = _lowest(buckets, sets, TRAIN)
        if pick < 0:
            pick = _lowest(buckets, sets, VAL)
        if pick >= 0:
            sets[pick] = TEST
    if TRAIN not in sets:
        pick = -1
        for i in range(n):
            if pick < 0 or buckets[i] > buckets[pick]:
                pick = i
        sets[pick] = TRAIN
    return sets


def _lowest(buckets: list[float], sets: list[str], wanted: str) -> int:
    pick = -1
    for i, b in enumerate(buckets):
        if sets[i] == wanted and (pick < 0 or b < buckets[pick]):
            pick = i
    return pick
