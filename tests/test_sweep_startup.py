import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SweepStartupTests(unittest.TestCase):
    def run_sweep(self, label=None, repetitions="1", enabled="1"):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            # Model bridge logging during Python startup and shutdown.
            (directory / "sitecustomize.py").write_text(
                "import os, atexit\n"
                "if os.environ.get('FCONV_ENABLE') == '1':\n"
                "    print('bridge startup log')\n"
                "    atexit.register(print, 'bridge exit report')\n"
            )
            runner = directory / "python"
            runner.write_text('#!/bin/sh\necho "RUNNER_STARTED PYTHONPATH=$PYTHONPATH"\nexit 0\n')
            runner.chmod(0o755)
            env = dict(os.environ, FCONV_ENABLE=enabled, FCONV_SOURCE_PATH=str(ROOT),
                       REPETITIONS=repetitions,
                       PYTHONPATH=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])
            env.pop("COMMIT_LABEL", None)
            if label is not None:
                env["COMMIT_LABEL"] = label
            return subprocess.run(
                ["bash", str(ROOT / "benchmark/run_i2v_sweep.sh")],
                env=env, capture_output=True, text=True, timeout=15,
            )

    def test_metadata_ignores_bridge_logs(self):
        result = self.run_sweep()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RUNNER_STARTED", result.stdout)
        self.assertNotIn("bridge startup log", result.stdout)
        self.assertNotIn("bridge exit report", result.stdout)
        self.assertIn(f"PYTHONPATH={ROOT}/benchmark/../fconv:", result.stdout)

    def test_invalid_label_fails_before_first_experiment(self):
        result = self.run_sweep("bad label\nbridge exit report")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("COMMIT_LABEL", result.stderr)
        self.assertNotIn("RUNNER_STARTED", result.stdout)

    def test_invalid_repetitions_fail_before_first_experiment(self):
        for repetitions in ("0", "-1", "abc", "08"):
            with self.subTest(repetitions=repetitions):
                result = self.run_sweep(repetitions=repetitions)
                self.assertEqual(result.returncode, 2)
                self.assertIn("REPETITIONS", result.stderr)
                self.assertNotIn("RUNNER_STARTED", result.stdout)

    def test_conv3d_ops_nn_sweep_does_not_need_valid_fconv_label(self):
        result = self.run_sweep(label="bad label", enabled="0")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn(f"PYTHONPATH={ROOT}/benchmark/../fconv:", result.stdout)


if __name__ == "__main__":
    unittest.main()
