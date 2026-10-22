"""Real CPU tensor/serialization tests; an NPU shim checks the helper's call boundaries."""
import contextlib
import importlib.util
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

spec = importlib.util.spec_from_file_location(
    "flaggems_helper", Path(__file__).resolve().parents[1] / "benchmark/convolution/conv3d_flaggems/conv3d_flaggems.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


@unittest.skipIf(torch is None, "CPU PyTorch is required")
class FlagGemsHelperTests(unittest.TestCase):
    def test_chunked_population_statistics(self):
        for chunk in (1, 2, 10):
            self.assertEqual(helper.error_statistics(torch.tensor([0., -1, 3, 0]),
                             torch.tensor([0., 0, 1, 4]), chunk), (0, 1.75, 2.1875))
        self.assertEqual(helper.error_statistics(torch.empty(0), torch.empty(0)), (0, 0, 0))
        bad, mean, variance = helper.error_statistics(torch.tensor([1., float("nan")]), torch.zeros(2), 1)
        self.assertEqual(bad, 1)
        self.assertTrue(math.isinf(mean) and math.isinf(variance))

    def test_random_statistics_match_full_population(self):
        generator = torch.Generator().manual_seed(42)
        actual = torch.randn(1097, generator=generator, dtype=torch.float64)
        reference = torch.randn(1097, generator=generator, dtype=torch.float64)
        errors = (actual - reference).abs()
        for chunk in (1, 17, 1024, 2048):
            bad, mean, variance = helper.error_statistics(actual, reference, chunk)
            self.assertEqual(bad, 0)
            self.assertAlmostEqual(mean, float(errors.mean()), places=12)
            self.assertAlmostEqual(variance, float(errors.var(correction=0)), places=12)

    def test_real_memfd_mapping_and_three_calls_for_all_dtypes_and_biases(self):
        for name in ("fp32", "fp16", "bf16"):
            for has_bias in (False, True):
                for matching in (False, True):
                    with self.subTest(dtype=name, bias=has_bias, matching=matching):
                        self.run_helper(name, has_bias, matching)

    def run_helper(self, name, has_bias, matching):
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]
        x = torch.arange(1*16*3*4*5, dtype=torch.float32).reshape(1,16,3,4,5).remainder(7).to(dtype)
        w = torch.arange(16*16*3*3*3, dtype=torch.float32).reshape(16,16,3,3,3).remainder(3).to(dtype)
        b = ((torch.arange(16, dtype=torch.float32) % 17 - 8) / 8).to(dtype if matching else torch.float32)
        expected = torch.nn.functional.conv3d(x.float(), w.float(), b.float() if has_bias else None).to(dtype)
        fds = []
        calls, recorded, syncs = [], [], []

        class Event:
            def __init__(self, enable_timing):
                assert enable_timing
            def record(self):
                recorded.append(self)
            def elapsed_time(self, stop):
                assert recorded == [self, stop, self, stop], "Both events must be primed outside timing"
                return 2.0

        def convolution(actual_x, actual_w, bias, **kwargs):
            self.assertTrue(torch.equal(actual_x, x) and torch.equal(actual_w, w))
            self.assertEqual(bias is not None, has_bias)
            if has_bias:
                self.assertTrue(torch.equal(bias, b))
                self.assertEqual(bias.dtype, b.dtype)
            self.assertEqual(kwargs, dict(stride=1, padding=0, dilation=1, groups=1))
            calls.append(1)
            return expected.clone()

        original_to = torch.Tensor.to
        def cpu_to(tensor, *args, **kwargs):
            if args and args[0] == "npu":
                args = ("cpu", *args[1:])
            if kwargs.get("device") == "npu":
                kwargs["device"] = "cpu"
            return original_to(tensor, *args, **kwargs)

        try:
            for tensor in (x, w, expected):
                fd = os.memfd_create("flaggems-test")
                fds.append(fd)
                # View raw bytes: NumPy has no native BF16 dtype.
                os.write(fd, tensor.view(torch.uint8).numpy().tobytes())
            args = [name, str(int(has_bias)), str(int(matching)), "4.0", *map(str, fds),
                    *map(str, (*x.shape, *w.shape, *expected.shape))]
            npu = types.SimpleNamespace(Event=Event, set_device=lambda _: None,
                                        synchronize=lambda: syncs.append(1))
            gems = types.SimpleNamespace(vendor_name="ascend", conv3d=convolution)
            output = io.StringIO()
            with patch.dict("sys.modules", {"torch_npu": types.ModuleType("torch_npu"), "flag_gems": gems}), \
                 patch.object(torch, "npu", npu, create=True), patch.object(torch.Tensor, "to", cpu_to), \
                 patch.object(helper.ctypes, "CDLL", return_value=types.SimpleNamespace(prctl=lambda *_: 0)), \
                 contextlib.redirect_stdout(output):
                helper.main(args)
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(syncs), 4)
            self.assertIn("conv3d_flaggems time: 2 ms", output.getvalue())
            self.assertIn("mean abs error=0, variance abs error=0", output.getvalue())
            self.assertTrue(all(line.startswith('  * ') for line in output.getvalue().splitlines()))
        finally:
            for fd in fds:
                os.close(fd)


class FlagGemsSetupTests(unittest.TestCase):
    def test_reuse_ascend_triton_or_install_local_compiler(self):
        for installed in (False, True):
            with self.subTest(installed=installed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                script = root / "profiling/benchmark/convolution/conv3d_flaggems/build.sh"
                script.parent.mkdir(parents=True)
                original = Path(__file__).resolve().parents[1] / "benchmark/convolution/conv3d_flaggems/build.sh"
                script.write_text(original.read_text())
                (root / "flaggems-packages").mkdir()
                binaries = root / "bin"
                binaries.mkdir()
                bootstrap = binaries / "python3"
                bootstrap.write_text(f"#!{sys.executable}\n" + r'''
import ast, os, pathlib, shutil, sys
args = sys.argv[1:]
if args[:2] == ['-m', 'venv']:
    target = pathlib.Path(args[-1]) / 'bin/python'
    target.parent.mkdir(parents=True)
    shutil.copyfile(__file__, target)
    target.chmod(0o755)
elif args == ['-']:
    code = sys.stdin.read()
    ast.parse(code)
    if 'importlib.metadata' in code:
        print('torch==2.10.0\ntorch-npu==2.10.0.post4\nnumpy==1.26.4')
    else:
        assert 'flag_gems.conv3d' in code
        print('Warm-up invoked')
elif args[:3] == ['-m', 'pip', 'install']:
    assert '--no-index' in args
    assert not any(arg.startswith('cann-shmem') for arg in args)
    assert ('flagtree==0.7.1a1+ascend3.5' in args) == (os.environ['TEST_COMPILER'] == '0')
    assert pathlib.Path(args[args.index('--constraint') + 1]).is_file()
    assert pathlib.Path(__file__).parent.name == 'bin'
    assert pathlib.Path(__file__).parent.parent.name == 'conv3d_flaggems-venv'
elif args[:1] == ['-c']:
    if 'triton.language.extra.cann' in args[1]:
        if os.environ['TEST_COMPILER'] == '0':
            sys.exit(1)
        print('Reusing Ascend Triton 3.5.0')
else:
    raise AssertionError(args)
''')
                bootstrap.chmod(0o755)
                env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                           FCONV_PYTHON='/missing/runtime/python', ASCEND_HOME_PATH='/fake/cann',
                           TEST_COMPILER=str(int(installed)))
                result = subprocess.run(['bash', str(script)], env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('Warm-up invoked', result.stdout)
                self.assertIn('export FCONV_PYTHON=', result.stdout)
                self.assertEqual('Reusing Ascend Triton 3.5.0' in result.stdout, installed)


if __name__ == "__main__":
    unittest.main()
