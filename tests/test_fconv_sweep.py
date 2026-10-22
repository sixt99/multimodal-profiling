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


    def run_fixture(self, body, rows, *, catlass=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'test_aclnn_fconv'
            exe.write_text(f'#!{sys.executable}\n' + body)
            exe.chmod(0o755)
            source = root / 'input.csv'
            self.make_csv(source, rows)
            with patch.dict(os.environ, {'COMMIT_LABEL': 'stats'}, clear=True), \
                 patch.object(artifact_paths, 'REPO_DIR', root), \
                 contextlib.redirect_stdout(io.StringIO()):
                status = sweep.main([str(source), '--exe', str(exe)] + (['--conv3d_catlass'] if catlass else []))
            results = {}
            for path in root.rglob('shapes_*.csv'):
                with path.open() as handle:
                    reader = csv.DictReader(handle)
                    results[path.stem] = (reader.fieldnames, list(reader))
            manifest = json.loads(next(root.rglob('run.json')).read_text())
            log = next(root.rglob('sweep.log')).read_text()
            return status, results, manifest, log

    @staticmethod
    def fixture_output(mean='0', variance='0', nonfinite=0):
        return (
            '  conv3d_ops_nn time: 0.015 ms\n  conv3d_ops_nn TFLOP/s: 2\n'
            '  Fconv time: 0.005 ms\n  Fconv TFLOP/s: 6\n'
            f'  Fconv error statistics: elements=18, nonfinite errors={nonfinite}, '
            f'mean abs error={mean}, variance abs error={variance}\n'
        )

    def test_error_statistics_parse_indentation_and_population_variance(self):
        stats = sweep.parse_error_stats(self.fixture_output('1.75', '2.1875'))
        self.assertEqual(stats, dict(elements=18, nonfinite_errors=0,
                                     mean_abs_error=1.75, variance_abs_error=2.1875))
        for mean, variance, count in (('nan','0',0), ('-1','0',0), ('0','-1',0),
                                     ('inf','inf',0), ('0','0',1), ('inf','inf',19)):
            with self.subTest(mean=mean, variance=variance, count=count), self.assertRaises(ValueError):
                sweep.parse_error_stats(self.fixture_output(mean, variance, count))
        with self.assertRaises(ValueError):
            sweep.parse_error_stats('')

    def test_numerical_errors_keep_metrics_without_verdicts(self):
        for mean, variance, nonfinite in (('2','3',0), ('inf','inf',1)):
            output = self.fixture_output(mean, variance, nonfinite)
            self.assertEqual(sweep.parse_metrics(output, 0), (2,6,3))
            status, results, manifest, log = self.run_fixture(
                f'print({output!r})\n', [dict(dtype='BF16',shape=SHAPE,has_bias=True)])
            self.assertEqual(status, 0)
            fields, saved = results['shapes_BF16']
            self.assertEqual(tuple(fields), sweep.COLUMNS)
            self.assertEqual(float(saved[0]['mean_abs_error']), float(mean))
            self.assertEqual(float(saved[0]['variance_abs_error']), float(variance))
            self.assertEqual(int(saved[0]['nonfinite_errors']), nonfinite)
            self.assertEqual(float(saved[0]['speedup']), 3)
            self.assertIsNone(manifest['runs'][0]['error'])
            self.assertNotIn('PASSED', log)
            self.assertNotIn('FAILED', log)
            self.assertFalse(set(fields) & {'correctness','mismatches','mismatch_percent','matches','max_abs_error','l2_error'})

    def test_runtime_errors_and_incomplete_reports_are_rejected(self):
        output = self.fixture_output()
        for status in (1,32,33,-9,139):
            with self.subTest(status=status), self.assertRaises(ValueError):
                sweep.parse_metrics(output, status)
        for broken in (output.replace('TFLOP/s: 6','TFLOP/s: nan'),
                       output.split('  Fconv error statistics:')[0]):
            with self.assertRaises(ValueError):
                sweep.parse_metrics(broken,0)

    def test_catlass_metrics_and_separate_error_statistics(self):
        output = ('  conv3d_catlass time: 0.010 ms\n  conv3d_catlass TFLOP/s: 3\n'
                  '  conv3d_catlass error statistics: elements=18, nonfinite errors=0, mean abs error=2, variance abs error=3\n')
        metrics = sweep.parse_conv3d_catlass_metrics(output,5)
        self.assertEqual(metrics, dict(conv3d_catlass_tflops=3,conv3d_catlass_time_us=10,
                                      conv3d_catlass_speedup=2,conv3d_catlass_elements=18,
                                      conv3d_catlass_nonfinite_errors=0,conv3d_catlass_mean_abs_error=2,
                                      conv3d_catlass_variance_abs_error=3))
        self.assertEqual(sweep.parse_conv3d_catlass_metrics('  conv3d_catlass skipped: unsupported shape',5),{})
        for invalid in ('',output.replace('0.010','0'),output.replace('TFLOP/s: 3','TFLOP/s: nan')):
            with self.assertRaises(ValueError):
                sweep.parse_conv3d_catlass_metrics(invalid,5)
        status, results, manifest, log = self.run_fixture(
            f'print({(self.fixture_output()+output)!r})\n',
            [dict(dtype='BF16',shape=SHAPE,has_bias=True)],catlass=True)
        self.assertEqual(status,0)
        fields, saved = results['shapes_BF16']
        self.assertEqual(float(saved[0]['mean_abs_error']),0)
        self.assertEqual(float(saved[0]['conv3d_catlass_mean_abs_error']),2)
        self.assertEqual(float(saved[0]['conv3d_catlass_variance_abs_error']),3)
        self.assertIsNone(manifest['runs'][0]['error'])
        self.assertFalse(any('correctness' in name or 'mismatch' in name or 'l2_error' in name or 'max_abs_error' in name for name in fields))

    def test_catlass_runtime_error_preserves_fconv_measurements(self):
        output = self.fixture_output()+'  conv3d_catlass execution error: missing plugin\n'
        status,results,manifest,_ = self.run_fixture(
            f'import sys\nprint({output!r})\nsys.exit(33)\n',
            [dict(dtype='BF16',shape=SHAPE,has_bias=True)],catlass=True)
        self.assertEqual(status,1)
        row=results['shapes_BF16'][1][0]
        self.assertEqual(float(row['fconv_tflops']),6)
        self.assertEqual(row['return_code'],'33')
        self.assertEqual(row['conv3d_catlass_time_us'],'')
        self.assertIn('missing plugin',manifest['runs'][0]['error'])

    def test_opt_in_columns_bias_and_fp32_skip(self):
        output = self.fixture_output()
        catlass_output = ('  conv3d_catlass time: 0.010 ms\n  conv3d_catlass TFLOP/s: 3\n'
                          '  conv3d_catlass error statistics: elements=18, nonfinite errors=0, mean abs error=0, variance abs error=0\n')
        body = ('import sys\n'+f'print({output!r})\n'+
                "if '--conv3d_catlass' in sys.argv and 'fp32' not in sys.argv:\n"+
                f'    print({catlass_output!r})\n')
        rows=[dict(dtype=dtype,shape=SHAPE,has_bias=bias)
              for dtype in ('FP32','BF16','FP16') for bias in (True,False)]
        for enabled in (False,True):
            status,results,manifest,_=self.run_fixture(body,rows,catlass=enabled)
            self.assertEqual(status,0)
            for dtype in ('FP32','BF16','FP16'):
                fields,saved=results['shapes_'+dtype]
                extra=enabled and dtype!='FP32'
                self.assertEqual(tuple(fields),sweep.COLUMNS+(sweep.CONV3D_CATLASS_COLUMNS if extra else ()))
                if extra:
                    self.assertEqual(saved[0]['conv3d_catlass_time_us'],'10.0')
                    self.assertEqual(saved[1]['conv3d_catlass_time_us'],'')
            for run in manifest['runs']:
                self.assertEqual('--conv3d_catlass' in run['command'],enabled and run['case']%2==1)


if __name__ == "__main__":
    unittest.main()
