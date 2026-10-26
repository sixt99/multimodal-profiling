import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SweepStartupTests(unittest.TestCase):
    def run_sweep(self, label=None, repetitions="1", enabled="1", devices="0", runner_body=None,
                  vae_dtype=None):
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
            runner.write_text(runner_body or '#!/bin/sh\necho "RUNNER_STARTED PYTHONPATH=$PYTHONPATH"\nexit 0\n')
            runner.chmod(0o755)
            env = dict(os.environ, FCONV_SOURCE_PATH=str(ROOT),
                       REPETITIONS=repetitions, ASCEND_RT_VISIBLE_DEVICES=devices,
                       PYTHONPATH=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])
            if enabled is None:
                env.pop("FCONV_ENABLE", None)
            else:
                env["FCONV_ENABLE"] = enabled
            env.pop("PYTORCH_NPU_ALLOC_CONF", None)
            env.pop("COMMIT_LABEL", None)
            if vae_dtype is None:
                env.pop("VAE_DTYPE", None)
            else:
                env["VAE_DTYPE"] = vae_dtype
            if label is not None:
                env["COMMIT_LABEL"] = label
            return subprocess.run(
                ["bash", str(ROOT / "benchmark/run_i2v_sweep.sh")],
                env=env, capture_output=True, text=True, timeout=15,
            )

    def test_vae_dtype_is_normalized_and_printed(self):
        default = self.run_sweep(enabled="0")
        bf16 = self.run_sweep(enabled="0", vae_dtype="BF16")
        self.assertEqual(default.returncode, 0, default.stdout + default.stderr)
        self.assertEqual(bf16.returncode, 0, bf16.stdout + bf16.stderr)
        self.assertIn("  VAE dtype: fp32\n", default.stdout)
        self.assertIn("  VAE dtype: bf16\n", bf16.stdout)

        invalid = self.run_sweep(enabled="0", vae_dtype="fp16")
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("VAE_DTYPE must be fp32 or bf16", invalid.stderr)
        self.assertNotIn("RUNNER_STARTED", invalid.stdout)

    def test_multiple_npus_split_every_experiment_once(self):
        runner = r'''#!/bin/sh
lock="$(dirname "$0")/npu-$ASCEND_RT_VISIBLE_DEVICES"
mkdir "$lock" || exit 99
trap 'rmdir "$lock"' EXIT
sleep 0.01
printf 'EXPERIMENT %s %s\n' "$ASCEND_RT_VISIBLE_DEVICES" "$*"
case "$ASCEND_RT_VISIBLE_DEVICES" in
    1) exit 3 ;;
    3) exit 1 ;;
esac
'''
        serial = self.run_sweep(enabled="0", runner_body=runner)
        parallel = self.run_sweep(enabled="0", devices="0,1,2,3", runner_body=runner)
        self.assertEqual(serial.returncode, 0, serial.stderr)
        self.assertEqual(parallel.returncode, 1, parallel.stderr)
        def experiments(result):
            return [line.split(" ", 2)[1:] for line in result.stdout.splitlines()
                    if line.startswith("EXPERIMENT ")]
        baseline, actual = experiments(serial), experiments(parallel)
        self.assertTrue(baseline)
        self.assertEqual(sorted(args for _, args in baseline), sorted(args for _, args in actual))
        counts = {device: sum(npu == device for npu, _ in actual) for device in "0123"}
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertIn(f"{counts['0'] + counts['2']} completed, {counts['1']} skipped, {counts['3']} failed", parallel.stderr)
        self.assertNotIn("File exists", parallel.stderr)

    def test_invalid_device_lists_fail_before_experiments(self):
        for devices in ("0,0", "0,00", "0,", "0,,1", "-1", "abc"):
            with self.subTest(devices=devices):
                result = self.run_sweep(enabled="0", devices=devices)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("RUNNER_STARTED", result.stdout)

    def test_metadata_ignores_bridge_logs(self):
        result = self.run_sweep()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RUNNER_STARTED", result.stdout)
        self.assertNotIn("bridge startup log", result.stdout)
        self.assertNotIn("bridge exit report", result.stdout)
        self.assertIn(f"PYTHONPATH={ROOT}/benchmark/../fconv:", result.stdout)

    def test_default_runs_native_then_fconv_for_each_configuration(self):
        runner = r'''#!/bin/sh
printf 'MODE\t%s\t%s\t%s\t%s\t%s\n' \
    "$FCONV_ENABLE" \
    "$ASCEND_RT_VISIBLE_DEVICES" \
    "${PYTORCH_NPU_ALLOC_CONF:-NONE}" \
    "${FCONV_GIT_COMMIT:-NONE}" \
    "$*"
'''
        result = self.run_sweep(enabled=None, devices="0,1", runner_body=runner)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        groups = {}
        for line in result.stdout.splitlines():
            if not line.startswith("MODE\t"):
                continue
            _, mode, device, allocator, commit, arguments = line.split("\t", 5)
            groups.setdefault(arguments, []).append((mode, device, allocator, commit))

        self.assertTrue(groups)
        for pair in groups.values():
            self.assertEqual([entry[0] for entry in pair], ["0", "1"])
            self.assertEqual(pair[0][1], pair[1][1])
            self.assertEqual(pair[0][2], pair[1][2])
            self.assertEqual(pair[0][2], "expandable_segments:True")
            self.assertEqual(pair[0][3], "NONE")
            self.assertNotEqual(pair[1][3], "NONE")

    def test_invalid_fconv_mode_list_fails_before_experiments(self):
        for enabled in ("", "2", "0 2", "0 0", "0,1"):
            with self.subTest(enabled=enabled):
                result = self.run_sweep(enabled=enabled)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertNotIn("RUNNER_STARTED", result.stdout)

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
