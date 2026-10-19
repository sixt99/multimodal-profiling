import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FconvStartupTests(unittest.TestCase):
    def run_python(self, enabled="1", *, failing_module=None, driver=False):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            modules = {
                "torch_npu": "",
                "fconv_npu": "patched = False\ndef enable_conv3d_patch():\n    global patched\n    patched = True\n",
            }
            if failing_module:
                modules[failing_module] = 'raise RuntimeError("simulated initialization failure")\n'
            for name, source in modules.items():
                (directory / f"{name}.py").write_text(source)
            script = directory / ("run_i2v.py" if driver else "inference.py")
            script.write_text(
                'import sys\n'
                'module = sys.modules.get("fconv_npu")\n'
                'print("PATCHED=" + str(bool(module and module.patched)))\n'
                'print("SCRIPT_STARTED")\n'
            )
            env = dict(os.environ, FCONV_ENABLE=enabled,
                       PYTHONPATH=str(ROOT / "fconv") + os.pathsep + tmp)
            return subprocess.run([sys.executable, str(script)], env=env,
                                  capture_output=True, text=True, timeout=10)

    def test_inference_starts_with_patch_enabled(self):
        result = self.run_python()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PATCHED=True", result.stdout)

    def test_native_inference_does_not_load_bridge(self):
        result = self.run_python(enabled="0", failing_module="torch_npu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PATCHED=False", result.stdout)

    def test_benchmark_driver_does_not_load_bridge(self):
        result = self.run_python(driver=True, failing_module="torch_npu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PATCHED=False", result.stdout)

    def test_initialization_errors_prevent_inference(self):
        for module in ("torch_npu", "fconv_npu"):
            with self.subTest(module=module):
                result = self.run_python(failing_module=module)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("SCRIPT_STARTED", result.stdout)
                self.assertIn("Cannot enable Fconv", result.stderr)

    def test_invalid_enable_value_prevents_inference(self):
        result = self.run_python(enabled="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("SCRIPT_STARTED", result.stdout)
        self.assertIn("FCONV_ENABLE must be 0 or 1", result.stderr)

    def test_benchmark_and_profiler_replay_enable_patch_in_inference(self):
        for profiled in (False, True):
            with self.subTest(profiled=profiled), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                (directory / "torch_npu.py").write_text("")
                (directory / "fconv_npu.py").write_text(
                    "patched = False\ndef enable_conv3d_patch():\n"
                    "    global patched\n    patched = True\n"
                )
                (directory / "model").mkdir()
                (directory / "image.png").touch()
                runner = directory / "inference.py"
                runner.write_text(
                    'import argparse\nfrom pathlib import Path\nimport fconv_npu\n'
                    'assert fconv_npu.patched, "inference did not load Fconv"\n'
                    'parser = argparse.ArgumentParser()\nparser.add_argument("--output")\n'
                    'args, _ = parser.parse_known_args()\n'
                    'Path(args.output).write_bytes(b"test video")\n'
                )
                profiler = directory / "msprof"
                profiler.write_text(
                    f'#!{sys.executable}\n'
                    'import os, shlex, subprocess, sys\nfrom pathlib import Path\n'
                    'assert os.environ["FCONV_ENABLE"] == "0", "profiler helpers must not enable Fconv"\n'
                    'assert "torch_npu" not in sys.modules, "profiler helpers loaded TorchNPU"\n'
                    'options = dict(arg.split("=", 1) for arg in sys.argv[1:])\n'
                    'code = subprocess.call(shlex.split(options["--application"]))\n'
                    'trace = Path(options["--output"]) / "PROF_test/op_summary.csv"\n'
                    'trace.parent.mkdir()\ntrace.write_text("header\\n")\n'
                    'sys.exit(code)\n'
                )
                profiler.chmod(0o755)
                env = dict(os.environ, FCONV_ENABLE="1", COMMIT_LABEL="test",
                           PYTHONPATH=str(ROOT / "fconv") + os.pathsep + tmp,
                           PATH=tmp + os.pathsep + os.environ["PATH"])
                command = [
                    sys.executable, str(ROOT / "benchmark/run_i2v.py"),
                    "--model", str(directory / "model"), "--image", str(directory / "image.png"),
                    "--runner", str(runner), "--prompt", "test", "--height", "32", "--width", "32",
                    "--num-frames", "1", "--num-inference-steps", "1", "--fps", "8", "--seed", "42",
                    "--experiments-dir", str(directory / "experiments"), "--remove-incomplete",
                ]
                if profiled:
                    command.append("--msprof")
                result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                manifest_path = next((directory / "experiments").glob("*/run.json"))
                self.assertEqual(json.loads(manifest_path.read_text())["status"], "completed")
                if profiled:
                    self.assertTrue((manifest_path.parent / "PROF_test/op_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
