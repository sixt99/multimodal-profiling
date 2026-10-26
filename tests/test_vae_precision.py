import os
from pathlib import Path
import subprocess
import sys
import unittest
import contextlib
import io
import json
import tempfile
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from vae_precision import configure_vae


@unittest.skipIf(torch is None, "PyTorch is required for precision execution tests")
class VaePrecisionTests(unittest.TestCase):
    def test_benchmark_external_runner_observation_and_missing_adapter(self):
        from benchmark import run_i2v

        for executes_vae in (True, False):
            with self.subTest(executes_vae=executes_vae), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                model = root / "model"
                model.mkdir()
                image = root / "image.png"
                image.touch()
                runner = root / "external_runner.py"
                runner.write_text('''
import sys
assert "--vae-dtype" not in sys.argv
import torch
class VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(1, 1, 1)
    def decode(self, x):
        return self.conv(x)
pipeline = torch.nn.Module()
pipeline.vae = VAE()
''' + ('pipeline.vae.decode(torch.ones(1, 1, 2, 2, 2))\n' if executes_vae else ''))
                experiments = root / "experiments"
                argv = ["run_i2v.py", "--model", str(model), "--runner", str(runner),
                        "--image", str(image), "--prompt", "test", "--height", "32",
                        "--width", "32", "--num-frames", "1", "--num-inference-steps", "1",
                        "--fps", "8", "--seed", "42", "--vae-dtype", "bf16",
                        "--experiments-dir", str(experiments)]
                with patch.object(sys, "argv", argv), \
                     patch.object(run_i2v, "collect_hardware_metadata", return_value={}), \
                     patch.dict(os.environ, {"FCONV_ENABLE": "0"}), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    result = run_i2v.main()
                self.assertEqual(result, 0 if executes_vae else 2)
                manifest = json.loads(next(experiments.glob("*/run.json")).read_text())
                self.assertEqual(manifest["parameters"]["vae_dtype"], "bf16")
                self.assertEqual(bool(manifest["vae_precision_observations"]), executes_vae)

    def make_vae(self):
        class VAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(1, 1, 1)

            def encode(self, pixels, *, indices):
                assert indices.dtype == torch.int64
                return self.conv(pixels)

            def decode(self, latents):
                return self.conv(latents)

            def forward(self, pixels):
                return self.conv(pixels)

        return VAE()

    def test_both_modes_override_input_weights_and_autocast(self):
        for mode, target in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            with self.subTest(mode=mode):
                vae = configure_vae(self.make_vae(), mode)
                for method in (vae.encode, vae.decode, vae.forward):
                    # Simulate a pipeline forcibly resetting the weights.
                    vae.to(dtype=torch.float32 if mode == "bf16" else torch.bfloat16)
                    kwargs = {"indices": torch.ones(1, dtype=torch.int64)} if method == vae.encode else {}
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        result = method(torch.ones(1, 1, 2, 2, 2), **kwargs)
                    self.assertEqual(result.dtype, target)
                    self.assertEqual(vae.conv.weight.dtype, target)

    def test_auto_leaves_methods_and_parameters_alone(self):
        vae = self.make_vae()
        original = vae.encode
        configure_vae(vae, "auto")
        self.assertEqual(vae.encode, original)
        self.assertFalse(hasattr(vae, "_benchmark_vae_dtype"))

    def test_worker_startup_and_existing_fconv_startup_coexist(self):
        root = Path(__file__).resolve().parents[1]
        environment = os.environ.copy()
        environment.update(
            BENCHMARK_VAE_DTYPE="bf16", FCONV_ENABLE="0",
            PYTHONPATH=os.pathsep.join([
                str(root / "precision_runtime"), str(root), str(root / "fconv"),
                environment.get("PYTHONPATH", ""),
            ]),
        )
        code = '''
import torch
class VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(1, 1, 1)
    def decode(self, x):
        return self.conv(x)
pipeline = torch.nn.Module()
pipeline.transformer = torch.nn.Linear(1, 1)
pipeline.vae = VAE()
assert pipeline.vae.decode(torch.ones(1, 1, 2, 2, 2)).dtype == torch.bfloat16
assert pipeline.transformer.weight.dtype == torch.float32
'''
        completed = subprocess.run(
            [sys.executable, "-c", code], env=environment,
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("[VAE precision]", completed.stdout)


if __name__ == "__main__":
    unittest.main()
