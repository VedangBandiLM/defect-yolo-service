"""Device choice and the GPU check, with a stand-in for PyTorch's CUDA probe (no GPU needed)."""
import types
import unittest
import warnings

import numpy as np

from dys_trainer.common import cuda_usable
from dys_trainer.train import DeviceError, resolve_device


class FakeTensor:
    def __init__(self, a):
        self.a = a

    def __matmul__(self, other):
        return FakeTensor(self.a @ other.a)

    def sum(self):
        return FakeTensor(self.a.sum())

    def item(self):
        return float(self.a)


def fake_torch(cuda="12.4", available=True, count=1, capability=(8, 6), archs=("sm_80", "sm_86", "sm_90"),
               op_fails=False, warn=None, wrong=False):
    def is_available():
        if warn:
            warnings.warn(warn)
        return available

    def ones(shape, device=None):
        if op_fails:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return FakeTensor(np.ones(shape) * (2 if wrong else 1))

    cuda_ns = types.SimpleNamespace(
        is_available=is_available, device_count=lambda: count, get_device_name=lambda i: "Stand-in GPU",
        get_device_capability=lambda i: capability, get_arch_list=lambda: list(archs), synchronize=lambda i: None)
    return types.SimpleNamespace(version=types.SimpleNamespace(cuda=cuda), cuda=cuda_ns, ones=ones)


class CudaUsableTests(unittest.TestCase):
    def test_usable(self):
        ok, reason, detail = cuda_usable(fake_torch())
        self.assertTrue(ok)
        self.assertIsNone(reason)
        self.assertEqual(detail["capability"], "8.6")

    def test_cpu_only_build(self):
        ok, reason, _ = cuda_usable(fake_torch(cuda=None))
        self.assertFalse(ok)
        self.assertIn("CPU-only build", reason)

    def test_driver_lost_warning_is_reported(self):
        ok, reason, detail = cuda_usable(fake_torch(available=False, warn="CUDA initialization: GPU is lost"))
        self.assertFalse(ok)
        self.assertIn("is_available() is False", reason)
        self.assertIn("GPU is lost", reason)

    def test_missing_index(self):
        ok, reason, _ = cuda_usable(fake_torch(count=1), index=1)
        self.assertFalse(ok)
        self.assertIn("does not exist", reason)

    def test_too_new_for_the_build(self):
        ok, reason, _ = cuda_usable(fake_torch(capability=(12, 0), archs=("sm_50", "sm_80", "sm_90")))
        self.assertFalse(ok)
        self.assertIn("no kernels", reason)

    def test_ptx_runs_on_newer_gpu(self):
        ok, _, _ = cuda_usable(fake_torch(capability=(12, 0), archs=("sm_80", "sm_90", "compute_90")))
        self.assertTrue(ok)

    def test_failing_or_wrong_test_operation(self):
        ok, reason, _ = cuda_usable(fake_torch(op_fails=True))
        self.assertFalse(ok)
        self.assertIn("test operation", reason)
        ok, reason, _ = cuda_usable(fake_torch(wrong=True))
        self.assertFalse(ok)
        self.assertIn("wrong result", reason)


class ResolveDeviceTests(unittest.TestCase):
    def probe(self, usable, reason="stand-in: no GPU"):
        calls = []

        def run(index):
            calls.append(index)
            return usable, (None if usable else reason), {"gpu": "Stand-in GPU"}
        return run, calls

    def test_cpu_never_probes(self):
        probe, calls = self.probe(True)
        self.assertEqual(resolve_device("cpu", True, probe)[:3], ("cpu", "cpu", None))
        self.assertEqual(calls, [])

    def test_auto(self):
        probe, _ = self.probe(True)
        self.assertEqual(resolve_device("auto", True, probe)[:3], ("0", "cuda:0", None))
        probe, _ = self.probe(False)
        self.assertEqual(resolve_device("auto", False, probe)[:3], ("cpu", "cpu", "stand-in: no GPU"))

    def test_gpu_index_with_and_without_fallback(self):
        probe, calls = self.probe(True)
        self.assertEqual(resolve_device("1", True, probe)[:3], ("1", "cuda:1", None))
        self.assertEqual(calls, [1])
        probe, _ = self.probe(False, "driver lost")
        self.assertEqual(resolve_device("0", True, probe)[:3], ("cpu", "cpu", "driver lost"))
        with self.assertRaises(DeviceError) as ctx:
            resolve_device("0", False, probe)
        self.assertIn("driver lost", str(ctx.exception))

    def test_require_gpu_never_falls_back_to_the_cpu(self):
        probe, _ = self.probe(True)
        self.assertEqual(resolve_device("auto", False, probe, require_gpu=True)[:3], ("0", "cuda:0", None))
        probe, calls = self.probe(False, "GPU is lost")
        for requested, fallback in (("auto", True), ("auto", False), ("0", True), ("1", True)):
            with self.assertRaises(DeviceError) as ctx:
                resolve_device(requested, fallback, probe, require_gpu=True)
            self.assertIn("GPU is lost", str(ctx.exception))
            self.assertIn("not trained on the CPU", str(ctx.exception))
        with self.assertRaises(DeviceError) as ctx:
            resolve_device("cpu", True, probe, require_gpu=True)
        self.assertIn("requires a GPU", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
