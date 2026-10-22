import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import artifact_paths
from benchmark import run_fconv_sweep as sweep


SHAPE = "1,16,1,6,6 16,16,1,1,1 1,16,1,6,6"


class FconvSweepTests(unittest.TestCase):
    def setUp(self):
        checker = patch.object(sweep, "load_shape_check", return_value=lambda *_: None)
        checker.start()
        self.addCleanup(checker.stop)

    def test_reported_times_are_converted_to_microseconds(self):
        times = sweep.parse_times(
            "conv3d_ops_nn time: 0.0356174 ms\nFconv time: 0.0197994 ms"
        )
        self.assertAlmostEqual(times[0], 35.6174)
        self.assertAlmostEqual(times[1], 19.7994)
        for value in ("nan", "0", "-1", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sweep.parse_times(f"conv3d_ops_nn time: {value} ms\nFconv time: 1 ms")
        with self.assertRaises(ValueError):
            sweep.parse_times("Fconv time: 1 ms")

    def make_csv(self, path, rows):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("dtype", "shape", "has_bias"))
            writer.writeheader()
            writer.writerows(rows)

    def test_conv3d_catlass_metrics_use_conv3d_catlass_over_fconv_time(self):
        metrics = sweep.parse_conv3d_catlass_metrics(
            'conv3d_catlass TFLOP/s: 3\nconv3d_catlass time: 0.010 ms\n'
            'conv3d_catlass correctness check PASSED (0 mismatches (0%), 18 matches, max abs error=0, L2 error=0)', 5)
        self.assertEqual(metrics, dict(conv3d_catlass_tflops=3, conv3d_catlass_time_us=10, conv3d_catlass_speedup=2,
                                      conv3d_catlass_correctness='PASSED', conv3d_catlass_mismatches=0,
                                      conv3d_catlass_mismatch_percent=0, conv3d_catlass_matches=18,
                                      conv3d_catlass_max_abs_error=0, conv3d_catlass_l2_error=0))
        self.assertEqual(sweep.parse_conv3d_catlass_metrics('conv3d_catlass skipped: unsupported shape', 5), {})
        for output in ('', 'conv3d_catlass TFLOP/s: nan\nconv3d_catlass time: 1 ms',
                       'conv3d_catlass TFLOP/s: 3\nconv3d_catlass time: 0 ms'):
            with self.subTest(output=output), self.assertRaises(ValueError):
                sweep.parse_conv3d_catlass_metrics(output, 5)

    def test_conv3d_catlass_opt_in_columns_bias_and_fp32_skip(self):
        for enabled in (False, True):
            with self.subTest(conv3d_catlass=enabled), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                exe = root / 'test_aclnn_fconv'
                exe.write_text(f'#!{sys.executable}\n' + '''import sys
print('conv3d_ops_nn time: 0.015 ms')
print('conv3d_ops_nn TFLOP/s: 2')
print('Fconv time: 0.005 ms')
print('Fconv TFLOP/s: 6')
print('Fconv correctness check PASSED')
if '--conv3d_catlass' in sys.argv:
    if 'fp32' in sys.argv:
        print('conv3d_catlass FP32 is not available.')
    else:
        print('conv3d_catlass time: 0.010 ms')
        print('conv3d_catlass TFLOP/s: 3')
        print('conv3d_catlass correctness check PASSED (0 mismatches (0%), 18 matches, max abs error=0, L2 error=0)')
''')
                exe.chmod(0o755)
                source = root / 'input.csv'
                self.make_csv(source, [dict(dtype=dtype, shape=SHAPE, has_bias=bias)
                                      for dtype in ('FP32', 'BF16', 'FP16') for bias in (True, False)])
                args = [str(source), '--exe', str(exe)] + (['--conv3d_catlass'] if enabled else [])
                with patch.dict(os.environ, {'COMMIT_LABEL': 'conv3d_catlass-test'}, clear=True), \
                     patch.object(artifact_paths, 'REPO_DIR', root), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(sweep.main(args), 0)
                results = next((root / 'results_conv3d_catlass-test/fconv_sweep').iterdir())
                for dtype in ('FP32', 'BF16', 'FP16'):
                    with (results / f'shapes_{dtype}.csv').open() as handle:
                        reader = csv.DictReader(handle)
                        has_conv3d_catlass = enabled and dtype != 'FP32'
                        self.assertEqual(tuple(reader.fieldnames), sweep.COLUMNS + (sweep.CONV3D_CATLASS_COLUMNS if has_conv3d_catlass else ()))
                        for row in reader:
                            self.assertEqual(float(row['speedup']), 3)
                            if has_conv3d_catlass and row["has_bias"] == "True":
                                self.assertEqual(float(row['conv3d_catlass_time_us']), 10)
                                self.assertEqual(float(row['conv3d_catlass_tflops']), 3)
                                self.assertEqual(float(row['conv3d_catlass_speedup']), 2)
                raw = next((root / 'experiments_conv3d_catlass-test/fconv_sweep').iterdir())
                manifest = json.loads((raw / 'run.json').read_text())
                self.assertEqual(manifest['conv3d_catlass'], enabled)
                for run in manifest['runs']:
                    self.assertEqual('--conv3d_catlass' in run['command'], enabled and run['case'] % 2 == 1)
                    self.assertEqual('--bias' in run['command'], run['case'] % 2 == 1)

    def test_conv3d_catlass_failure_keeps_conv3d_ops_nn_fconv_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'test_aclnn_fconv'
            exe.write_text(f'#!{sys.executable}\n' + '''import sys
print('conv3d_ops_nn time: 0.015 ms')
print('conv3d_ops_nn TFLOP/s: 2')
print('Fconv time: 0.005 ms')
print('Fconv TFLOP/s: 6')
print('conv3d_catlass failed: missing plugin')
print('Fconv correctness check PASSED (0 mismatches (0%), 18 matches, max abs error=0, L2 error=0)')
print('aclnnFconvTest failed. ERROR: 500001')
sys.exit(500001 % 256)
''')
            exe.chmod(0o755)
            source = root / 'input.csv'
            self.make_csv(source, [dict(dtype='BF16', shape=SHAPE, has_bias=True)])
            with patch.dict(os.environ, {'COMMIT_LABEL': 'conv3d_catlass-test'}, clear=True), \
                 patch.object(artifact_paths, 'REPO_DIR', root), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main([str(source), '--exe', str(exe), '--conv3d_catlass']), 1)
            results = next((root / 'results_conv3d_catlass-test/fconv_sweep').iterdir())
            with (results / 'shapes_BF16.csv').open() as handle:
                saved = next(csv.DictReader(handle))
            self.assertEqual(float(saved['fconv_tflops']), 6)
            self.assertEqual(float(saved['conv3d_ops_nn_time_us']), 15)
            self.assertEqual(float(saved['fconv_time_us']), 5)
            self.assertEqual(saved['error_code'], '500001')
            self.assertEqual(int(saved['return_code']), 500001 % 256)
            self.assertEqual(saved['conv3d_catlass_tflops'], '')
            raw = next((root / 'experiments_conv3d_catlass-test/fconv_sweep').iterdir())
            manifest = json.loads((raw / 'run.json').read_text())
            self.assertEqual(manifest['runs'][0]['error'], 'conv3d_catlass failed: missing plugin')

    def test_conv3d_catlass_failure_exit_preserves_completed_metrics_only(self):
        output = (
            'conv3d_ops_nn TFLOP/s: 2\nFconv TFLOP/s: 6\n'
            'Fconv correctness check PASSED (0 mismatches (0%), 18 matches, max abs error=0, L2 error=0)\n'
            'conv3d_catlass failed: missing plugin\naclnnFconvTest failed. ERROR: 500001\n'
        )
        self.assertEqual(sweep.parse_metrics(output, 500001 % 256), (2, 6, 3))
        with self.assertRaisesRegex(ValueError, 'conv3d_catlass failed: missing plugin'):
            sweep.parse_conv3d_catlass_metrics(output, 5)
        for invalid in (output.replace('ERROR: 500001', 'ERROR: 123'),
                        output.replace('Fconv correctness check PASSED', 'Incomplete correctness'),
                        output.replace('conv3d_catlass failed:', 'Unrelated failure:')):
            with self.subTest(output=invalid), self.assertRaises(ValueError):
                sweep.parse_metrics(invalid, 500001 % 256)

    def test_conv3d_catlass_numerical_failure_is_separate_and_keeps_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'test_aclnn_fconv'
            exe.write_text(f'#!{sys.executable}\n' + '''import sys
print('conv3d_ops_nn time: 0.015 ms')
print('conv3d_ops_nn TFLOP/s: 2')
print('Fconv time: 0.005 ms')
print('Fconv TFLOP/s: 6')
print('conv3d_catlass time: 0.010 ms')
print('conv3d_catlass TFLOP/s: 3')
print('conv3d_catlass correctness check FAILED (1 mismatches (50%), 1 matches, max abs error=2, L2 error=2)')
print('Fconv correctness check PASSED (0 mismatches (0%), 2 matches, max abs error=0, L2 error=0)')
print('aclnnFconvTest failed. ERROR: 500001')
sys.exit(500001 % 256)
''')
            exe.chmod(0o755)
            source = root / 'input.csv'
            self.make_csv(source, [dict(dtype='BF16', shape=SHAPE, has_bias=True)])
            with patch.dict(os.environ, {'COMMIT_LABEL': 'conv3d_catlass-test'}, clear=True), \
                 patch.object(artifact_paths, 'REPO_DIR', root), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main([str(source), '--exe', str(exe), '--conv3d_catlass']), 1)
            results = next((root / 'results_conv3d_catlass-test/fconv_sweep').iterdir())
            with (results / 'shapes_BF16.csv').open() as handle:
                saved = next(csv.DictReader(handle))
            self.assertEqual(saved['correctness'], 'PASSED')
            self.assertEqual(saved['conv3d_catlass_correctness'], 'FAILED')
            self.assertEqual(saved['conv3d_catlass_mismatches'], '1')
            self.assertEqual(saved['conv3d_catlass_matches'], '1')
            self.assertEqual(float(saved['conv3d_catlass_mismatch_percent']), 50)
            self.assertEqual(float(saved['conv3d_catlass_max_abs_error']), 2)
            self.assertEqual(float(saved['conv3d_catlass_l2_error']), 2)
            self.assertEqual(float(saved['conv3d_catlass_time_us']), 10)
            self.assertEqual(float(saved['conv3d_catlass_speedup']), 2)
            raw = next((root / 'experiments_conv3d_catlass-test/fconv_sweep').iterdir())
            manifest = json.loads((raw / 'run.json').read_text())
            self.assertEqual(manifest['runs'][0]['error'], 'conv3d_catlass correctness check failed (measurements saved)')

    def test_exported_and_canonical_shapes(self):
        expected = ((1, 16, 1, 6, 6), (16, 16, 1, 1, 1), (1, 16, 1, 6, 6))
        self.assertEqual(sweep.parse_shape(SHAPE), expected)
        canonical = " -> ".join("(" + ", ".join(map(str, shape)) + ")" for shape in expected)
        self.assertEqual(sweep.parse_shape(canonical), expected)
        with self.assertRaises(ValueError):
            sweep.parse_shape(SHAPE.replace("16,16,1,1,1", "16,32,1,1,1"))

    def test_directory_deduplication_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_csv(root / "shapes_FP32.csv", [{"dtype": "FP32", "shape": SHAPE}] * 2)
            self.make_csv(root / "shapes_BF16.csv", [{"dtype": "BF16", "shape": SHAPE}])
            (root / "other.csv").write_text("unrelated\nvalue\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(len(sweep.read_cases([root])), 2)
                overridden = sweep.read_cases([root], "FP16")
            self.assertEqual(len(overridden), 1)
            self.assertEqual(overridden[0][0], "FP16")

    def test_shape_only_csv_defaults_to_fp32(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            path.write_text('shape\n"' + SHAPE + '"\n')
            self.assertEqual(sweep.read_cases([path])[0][0], "FP32")
            self.assertTrue(sweep.read_cases([path])[0][2])

    def test_bias_parsing_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            self.make_csv(path, [{"dtype": "BF16", "shape": SHAPE, "has_bias": bias}
                                 for bias in ("True", "False", "true", "1", "0")])
            cases = sweep.read_cases([path])
            self.assertEqual([case[2] for case in cases], [True, False])
            self.make_csv(path, [{"dtype": "BF16", "shape": SHAPE, "has_bias": "maybe"}])
            with self.assertRaisesRegex(ValueError, "input.csv:2:.*has_bias"):
                sweep.read_cases([path])

    def test_rejects_failed_correctness_and_invalid_metrics(self):
        valid = "conv3d_ops_nn TFLOP/s: 2 TFLOP/s\nFconv TFLOP/s: 6 TFLOP/s\nFconv correctness check PASSED"
        self.assertEqual(sweep.parse_metrics(valid, 0), (2, 6, 3))
        for output, status in ((valid, 1), (valid.replace("PASSED", "FAILED"), 0),
                               (valid.replace(": 6", ": nan"), 0), ("Fconv correctness check PASSED", 0)):
            with self.assertRaises(ValueError):
                sweep.parse_metrics(output, status)

    def test_completed_comparison_failure_keeps_metrics_but_runtime_errors_do_not(self):
        output = (
            "conv3d_ops_nn TFLOP/s: 2\nFconv TFLOP/s: 6\n"
            "Fconv correctness check FAILED (2 mismatches (10%), 18 matches, max abs error=6, L2 error=3.5)\n"
            "aclnnFconvTest failed. ERROR: 500000\n"
        )
        self.assertEqual(sweep.parse_metrics(output, 32), (2, 6, 3))
        for status in (-9, 1, 139):
            with self.subTest(status=status), self.assertRaises(ValueError):
                sweep.parse_metrics(output, status)
        with self.assertRaises(ValueError):
            sweep.parse_metrics(output.replace("ERROR: 500000", "ERROR: 123"), 32)
        passed = sweep.parse_correctness(output.replace("FAILED", "PASSED"))
        self.assertEqual(passed["correctness"], "PASSED")
        self.assertEqual(passed["l2_error"], 3.5)

    def test_sweep_runs_executable_and_persists_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "test_aclnn_fconv"
            exe.write_text(f"#!{sys.executable}\n" + '''import sys
print('ARGS', repr(sys.argv[1:]))
print('conv3d_ops_nn time: 0.015 ms')
print('Fconv time: 0.005 ms')
print('conv3d_ops_nn TFLOP/s: 2 TFLOP/s')
print('Fconv TFLOP/s: 6 TFLOP/s')
assert sys.argv[-1] == ('--bias' if sys.argv[4] == 'bf16' else '--no-bias')
if sys.argv[4] == 'bf16':
    print('Fconv correctness check FAILED (1215074 mismatches (1.7041%), 70088094 matches, max abs error=6, L2 error=3594.24)')
    print('aclnnFconvTest failed. ERROR: 500000')
    sys.exit(32)
print('Fconv correctness check PASSED')
''')
            exe.chmod(0o755)
            path = root / "input.csv"
            self.make_csv(path, [{"dtype": dtype, "shape": SHAPE, "has_bias": dtype == "BF16"}
                                 for dtype in ("FP32", "BF16")])
            with patch.dict(os.environ, {"COMMIT_LABEL": "snake-test"}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(sweep.main([str(path), "--exe", str(exe)]), 1)
            result_dir = next((root / "results_snake-test/fconv_sweep").iterdir())
            with (result_dir / "shapes_FP32.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), sweep.COLUMNS)
                row = next(reader)
            self.assertEqual(row["shape"], SHAPE)
            self.assertEqual(row["has_bias"], "False")
            self.assertAlmostEqual(float(row["arithmetic_intensity"]), 13.090909090909092)
            self.assertEqual(row["error_code"], "0")
            self.assertEqual(row["return_code"], "0")
            self.assertEqual(float(row["speedup"]), 3)
            self.assertEqual(float(row["conv3d_ops_nn_time_us"]), 15)
            self.assertEqual(float(row["fconv_time_us"]), 5)
            with (result_dir / "shapes_BF16.csv").open() as handle:
                failed = next(csv.DictReader(handle))
                self.assertEqual(failed["has_bias"], "True")
                self.assertEqual(float(failed["speedup"]), 3)
                self.assertEqual(float(failed["conv3d_ops_nn_time_us"]), 15)
                self.assertEqual(float(failed["fconv_time_us"]), 5)
                self.assertEqual(failed["error_code"], "500000")
                self.assertEqual(failed["return_code"], "32")
                self.assertEqual(failed["correctness"], "FAILED")
                self.assertEqual(int(failed["mismatches"]), 1215074)
                self.assertEqual(float(failed["mismatch_percent"]), 1.7041)
                self.assertEqual(int(failed["matches"]), 70088094)
                self.assertEqual(float(failed["max_abs_error"]), 6)
                self.assertEqual(float(failed["l2_error"]), 3594.24)
            raw_dir = next((root / "experiments_snake-test/fconv_sweep").iterdir())
            manifest = json.loads((raw_dir / "run.json").read_text())
            self.assertEqual(manifest["runs"][0]["command"][1:], SHAPE.split() + ["fp32", "--no-bias"])
            self.assertEqual(manifest["runs"][1]["command"][1:], SHAPE.split() + ["bf16", "--bias"])
            self.assertIsNone(manifest["runs"][0]["error"])
            self.assertIsNotNone(manifest["runs"][1]["error"])
            self.assertEqual(list(raw_dir.glob("*.log")), [raw_dir / "sweep.log"])
            log = (raw_dir / 'sweep.log').read_text()
            self.assertIn('----- [1/2] FP32 -----', log)
            self.assertIn('----- [2/2] BF16 -----', log)
            self.assertIn('Fconv correctness check PASSED', log)
            self.assertIn('Fconv correctness check FAILED', log)
            self.assertIn('ERROR: correctness check failed (measurements saved)', log)
            self.assertEqual([run['log'] for run in manifest['runs']], ['sweep.log', 'sweep.log'])
            self.assertEqual([run['case'] for run in manifest['runs']], [1, 2])

    def test_dry_run_uses_target_commit_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "test_aclnn_fconv"
            exe.write_text("#!/bin/sh\nexit 1\n")
            exe.chmod(0o755)
            path = root / "input.csv"
            self.make_csv(path, [{"dtype": "FP32", "shape": SHAPE}])
            output = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(artifact_paths.subprocess, "check_output", return_value="abcdef123456\n"), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(sweep.main([str(path), "--exe", str(exe), "--dry-run"]), 0)
            self.assertIn("results_abcdef123456", output.getvalue())
            self.assertIn("fp32", output.getvalue())
            self.assertEqual(list(root.glob("results_*")), [])
            self.assertEqual(list(root.glob("experiments_*")), [])

    def test_unsupported_shape_is_skipped_without_running_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "test_aclnn_fconv"
            exe.write_text("#!/bin/sh\nexit 99\n")
            exe.chmod(0o755)
            path = root / "input.csv"
            self.make_csv(path, [{"dtype": "BF16", "shape": SHAPE}])
            output = io.StringIO()
            with patch.dict(os.environ, {"COMMIT_LABEL": "skip"}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(sweep, "load_shape_check", return_value=lambda *_: "direct_cin_unaligned"), \
                 patch.object(sweep.subprocess, "run") as run, \
                 contextlib.redirect_stdout(output):
                self.assertEqual(sweep.main([str(path), "--exe", str(exe)]), 0)
                run.assert_not_called()
            self.assertIn("[1/1]", output.getvalue())
            self.assertNotIn("SKIPPED:", output.getvalue())
            self.assertNotIn("Speedup:", output.getvalue())
            self.assertNotIn("FAILED:", output.getvalue())
            manifest = json.loads(next(root.rglob("run.json")).read_text())
            self.assertEqual(manifest["runs"][0]["skip_reason"], "direct_cin_unaligned")
            self.assertIsNone(manifest["runs"][0]["error"])
            with next(root.rglob("shapes_BF16.csv")).open() as handle:
                self.assertEqual(next(csv.DictReader(handle))["speedup"], "")
            self.assertIn("SKIPPED: direct_cin_unaligned", next(root.rglob("sweep.log")).read_text())

    def test_timeout_keeps_partial_log_and_blank_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "test_aclnn_fconv"
            exe.write_text("#!/bin/sh\nexit 0\n")
            exe.chmod(0o755)
            path = root / "input.csv"
            self.make_csv(path, [{"dtype": "FP32", "shape": SHAPE}])
            timeout = sweep.subprocess.TimeoutExpired([str(exe)], 1, output=b"partial output\n")
            with patch.dict(os.environ, {"COMMIT_LABEL": "timeout"}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(sweep.subprocess, "run", side_effect=timeout), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(sweep.main([str(path), "--exe", str(exe)]), 1)
            log = next((root / "experiments_timeout").rglob("*.log"))
            self.assertEqual(log.name, 'sweep.log')
            self.assertIn('----- [1/1] FP32 -----', log.read_text())
            self.assertIn('partial output\n', log.read_text())
            self.assertIn('ERROR: timeout after', log.read_text())
            result = next((root / "results_timeout").rglob("shapes_FP32.csv"))
            with result.open() as handle:
                self.assertEqual(next(csv.DictReader(handle))["fconv_tflops"], "")


if __name__ == "__main__":
    unittest.main()
