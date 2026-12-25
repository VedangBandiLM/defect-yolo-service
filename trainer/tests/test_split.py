"""The file-hash-1 split rule against the shared golden vectors (spec/golden/split-golden.json)."""
import hashlib
import json
import unittest

from dys_trainer.common import ordinal_key
from dys_trainer.split import assign, bucket, bucket_from_hex

from .helpers import GOLDEN_SPLIT


class GoldenSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(GOLDEN_SPLIT.read_text(encoding="utf-8"))

    def test_rule_name(self):
        self.assertEqual(self.golden["rule"], "file-hash-1")

    def test_every_bucket_case(self):
        cases = self.golden["bucket_cases"]
        self.assertGreater(len(cases), 0)
        for k, case in enumerate(cases):
            data = bytes.fromhex(case["bytes_hex"])
            digest = hashlib.sha256(data).digest()
            self.assertEqual(digest.hex(), case["sha256"], f"bucket case {k}: SHA-256")
            self.assertEqual(bucket(digest), case["bucket"], f"bucket case {k}")
            self.assertEqual(bucket_from_hex(case["sha256"]), case["bucket"], f"bucket case {k} from hex")

    def test_every_assign_case(self):
        cases = self.golden["assign_cases"]
        self.assertGreater(len(cases), 0)
        for k, case in enumerate(cases):
            got = assign(case["buckets"], case["test_percent"], case["val_percent"], case["min_images_to_test"])
            self.assertEqual(got, case["expected"], f"assign case {k}: {case}")


class SplitRuleTests(unittest.TestCase):
    def test_small_class_all_train(self):
        self.assertEqual(assign([1.0, 2.0, 3.0], 50, 10, 4), ["train"] * 3)
        self.assertEqual(assign([1.0], 50, 10, 0), ["train"])

    def test_forced_test_takes_lowest_train(self):
        self.assertEqual(assign([90.0, 40.0, 40.0, 70.0], 10, 0, 0), ["train", "test", "train", "train"])

    def test_forced_test_from_val_when_no_train_left(self):
        # every item is val; the lowest val moves to test, then the highest moves back to train
        self.assertEqual(assign([12.0, 11.0, 13.0], 10, 80, 0), ["val", "test", "train"])

    def test_ordinal_order_is_utf16_code_units(self):
        names = ["b", "B", "a", "\U0001F600", "\uff21", "a1", "A"]
        ordered = sorted(names, key=ordinal_key)
        self.assertEqual(ordered, ["A", "B", "a", "a1", "b", "\U0001F600", "\uff21"])


if __name__ == "__main__":
    unittest.main()
