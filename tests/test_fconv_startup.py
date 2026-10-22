import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FconvStartupTests(unittest.TestCase):
    def run_python(self, enabled="1", *, failing_module=None, driver=False,
                   command_prefix=None, script_source=None):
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
            script.write_text(script_source or (
                'import sys\n'
                'module = sys.modules.get("fconv_npu")\n'
                'print("PATCHED=" + str(bool(module and module.patched)))\n'
                'print("SCRIPT_STARTED")\n'
            ))
            env = dict(os.environ, FCONV_ENABLE=enabled,
                       PYTHONPATH=str(ROOT / "fconv") + os.pathsep + tmp)
            arguments = (["-c", command_prefix + "\n" + script.read_text()]
                         if command_prefix is not None else [str(script)])
            return subprocess.run([sys.executable, *arguments], env=env,
                                  capture_output=True, text=True, timeout=10)

    def test_inference_starts_with_patch_enabled(self):
        result = self.run_python()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PATCHED=True", result.stdout)

    def test_conv3d_ops_nn_inference_does_not_load_bridge(self):
        result = self.run_python(enabled="0", failing_module="torch_npu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PATCHED=False", result.stdout)

    def test_multiprocessing_helpers_do_not_load_bridge(self):
        for helper in ("forkserver", "resource_tracker"):
            with self.subTest(helper=helper):
                result = self.run_python(
                    failing_module="torch_npu",
                    command_prefix=f"from multiprocessing.{helper} import main;",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("PATCHED=False", result.stdout)

    def test_ordinary_python_c_still_loads_bridge(self):
        result = self.run_python(command_prefix="import sys;")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PATCHED=True", result.stdout)

    def test_forkserver_does_not_preload_inference_script(self):
        result = self.run_python(script_source='''import multiprocessing as mp
import sys

# Real inference scripts import accelerator libraries at module scope. Detect
# their accidental execution in the server, while allowing child preparation.
if __name__ == "__mp_main__" and mp.current_process().name == "MainProcess":
    raise RuntimeError("inference script was preloaded in the forkserver")

def worker(connection):
    connection.send("torch_npu" in sys.modules)
    connection.close()

if __name__ == "__main__":
    assert "torch_npu" in sys.modules
    context = mp.get_context("forkserver")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=worker, args=(sender,))
    process.start()
    sender.close()
    assert receiver.poll(5), "forkserver child did not respond"
    assert receiver.recv() is False, "forkserver initialized TorchNPU"
    process.join(5)
    assert process.exitcode == 0, process.exitcode
    receiver.close()
    print("CHILD_STARTED")
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CHILD_STARTED", result.stdout)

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
