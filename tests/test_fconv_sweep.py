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
            self.make_csv(path, [{"dtype": "BF16", "shape": SHAPE}])
            output = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(artifact_paths.subprocess, "check_output", return_value="abcdef123456\n"), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(sweep.main([str(path), "--exe", str(exe), "--dry-run"]), 0)
            self.assertIn("results_abcdef123456", output.getvalue())
            self.assertIn("bf16", output.getvalue())
            for flag in ("--ops-nn", "--fconv", "--catlass", "--ascendc"):
                self.assertIn(flag, output.getvalue())
            self.assertEqual(list(root.glob("results_*")), [])
            self.assertEqual(list(root.glob("experiments_*")), [])

    def test_default_executable_and_fconv_checkout_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.csv"
            self.make_csv(source, [{"dtype": "BF16", "shape": SHAPE}])
            repo = Path(sweep.__file__).resolve().parents[1]
            output = io.StringIO()
            real_is_file = Path.is_file
            with patch.dict(os.environ, {"COMMIT_LABEL": "separate"}, clear=True), \
                 patch.object(Path, "is_file", autospec=True, side_effect=lambda path:
                              path == repo / "build/convolution/convolution_benchmark" or real_is_file(path)), \
                 patch.object(sweep.os, "access", return_value=True), \
                 patch.object(sweep, "load_shape_check", return_value=lambda *_: None) as checker, \
                 contextlib.redirect_stdout(output):
                self.assertEqual(sweep.main([str(source), "--dry-run"]), 0)
                checker.assert_called_once_with(repo.parent / "ops-nn-fconv-9.1.0")
            self.assertIn(str(repo / "build/convolution/convolution_benchmark"), output.getvalue())

    def test_stable_results_resume_and_rerun_preserves_other_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "benchmark"
            exe.write_text("#!/bin/sh\nexit 99\n")
            exe.chmod(0o755)
            source = root / "input.csv"
            self.make_csv(source, [{"dtype": "BF16", "shape": SHAPE, "has_bias": True}])
            result_dir = root / "results_resume/fconv_sweep"
            result = result_dir / "shapes_BF16.csv"
            output = self.fixture_output()
            preprocess_times = {"input": 0.001, "weights": 0.002, "both": 0.004}
            with patch.dict(os.environ, {"COMMIT_LABEL": "resume"}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(sweep.subprocess, "run") as run, \
                 contextlib.redirect_stdout(io.StringIO()) as console:
                def benchmark(command, **_kwargs):
                    stdout = output
                    if command[-1].startswith("--preprocess-only="):
                        stage = command[-1].split("=")[1]
                        stdout = f"Fconv preprocessing time: {preprocess_times[stage]} ms\n"
                    return sweep.subprocess.CompletedProcess(command, 0, stdout)

                run.side_effect = benchmark
                args = [str(source), "--exe", str(exe), "--ops-nn", "--fconv"]
                self.assertEqual(sweep.main(args), 0)
                self.assertTrue(result.is_file())
                self.assertEqual(run.call_count, 4)
                self.assertEqual([call.args[0][-2:] for call in run.call_args_list[1:]], [
                    ["--fconv", f"--preprocess-only={stage}"] for stage in preprocess_times
                ])
                original = result.read_bytes()
                self.assertEqual(sweep.main(args), 0)
                self.assertEqual(run.call_count, 4)
                self.assertEqual(result.read_bytes(), original)
                self.assertIn("Skipping existing row", console.getvalue())
                # Backfill a legacy row without running the comparison again.
                with result.open(newline="") as handle:
                    legacy_row = next(csv.DictReader(handle))
                self.assertRegex(legacy_row["updated_at_utc"],
                                 r"^\d{4}-\d{2}-\d{2}T.*\+00:00$")
                del legacy_row["updated_at_utc"]
                del legacy_row["fconv_preprocess_input_time_us"]
                del legacy_row["fconv_preprocess_weights_time_us"]
                with result.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=legacy_row)
                    writer.writeheader()
                    writer.writerow(legacy_row)
                self.assertEqual(sweep.main(args), 0)
                self.assertEqual(run.call_count, 6)
                self.assertEqual([call.args[0][-2:] for call in run.call_args_list[4:]], [
                    ["--fconv", "--preprocess-only=input"], ["--fconv", "--preprocess-only=weights"]
                ])
                # A different bias/dtype is a different case, not a cache hit.
                self.make_csv(source, [dict(dtype="BF16", shape=SHAPE, has_bias=b) for b in (True, False)] +
                              [dict(dtype="FP32", shape=SHAPE, has_bias=True)])
                self.assertEqual(sweep.main(args), 0)
                self.assertEqual(run.call_count, 14)
                self.assertFalse((result_dir / "shapes_FP16.csv").exists())
                with result.open() as handle:
                    saved = list(csv.DictReader(handle))
                self.assertEqual(len(saved), 2)
                self.assertTrue(all(row["updated_at_utc"] for row in saved))
                # Rerun only ops-nn: preserve Fconv/error columns and refresh ratios.
                output = output.replace("time: 0.015", "time: 0.030")
                self.make_csv(source, [dict(dtype="BF16", shape=SHAPE, has_bias=True)])
                self.assertEqual(sweep.main([str(source), "--exe", str(exe), "--ops-nn", "--rerun-existing"]), 0)
                self.assertEqual(run.call_count, 15)
                with result.open() as handle:
                    saved = list(csv.DictReader(handle))
                self.assertEqual(len(saved), 2)
                row = next(row for row in saved if row["has_bias"] == "True")
                self.assertEqual(float(row["conv3d_ops_nn_time_us"]), 30)
                self.assertEqual(float(row["fconv_time_us"]), 5)
                self.assertEqual(float(row["fconv_preprocess_input_time_us"]), 1)
                self.assertEqual(float(row["fconv_preprocess_weights_time_us"]), 2)
                self.assertEqual(float(row["fconv_preprocess_time_us"]), 4)
                self.assertEqual(float(row["speedup"]), 6)
                self.assertEqual(float(row["mean_abs_error"]), 0)
                # Completed cache hits do not require an installed executable.
                self.assertEqual(sweep.main([str(source), "--exe", str(root / "missing")]), 0)
                self.assertEqual(run.call_count, 15)

    def test_legacy_results_seed_stable_csv_and_dry_run_does_not_migrate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.csv"
            self.make_csv(source, [dict(dtype="BF16", shape=SHAPE)])
            result_dir = root / "results_legacy/fconv_sweep"
            old = result_dir / "20261026_121106_724866Z/shapes_BF16.csv"
            old.parent.mkdir(parents=True)
            self.make_csv(old, [dict(dtype="BF16", shape=SHAPE)])
            original = old.read_bytes()
            stable = result_dir / "shapes_BF16.csv"
            with patch.dict(os.environ, {"COMMIT_LABEL": "legacy"}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(sweep.subprocess, "run") as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main([str(source), "--dry-run"]), 0)
                self.assertFalse(stable.exists())
                self.assertFalse((result_dir / ".sweep.lock").exists())
                self.assertEqual(sweep.main([str(source)]), 0)
                self.assertTrue(stable.is_file())
                self.assertEqual(old.read_bytes(), original)
                self.assertFalse((root / "experiments_legacy").exists())
                run.assert_not_called()
                with stable.open() as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), 1)

    def test_result_lock_rejects_overlapping_writers_and_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with sweep.results_lock(root, False):
                with self.assertRaisesRegex(ValueError, "Another sweep"):
                    with sweep.results_lock(root, False):
                        self.fail("second writer acquired lock")
            with sweep.results_lock(root, False):
                pass

    def test_resume_rejects_duplicate_saved_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shapes_BF16.csv"
            row = dict(dtype="BF16", shape=SHAPE, has_bias=True)
            self.make_csv(path, [row, row])
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                sweep.load_existing_rows(path.parent)
            self.assertEqual(path.read_bytes(), original)

    def test_legacy_latest_wins_and_stable_file_takes_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for stamp, timing in (("20261026_121106_724866Z", 5), ("20261027_121106_724866Z", 9)):
                path = root / stamp / "shapes_BF16.csv"
                path.parent.mkdir()
                with path.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["dtype", "shape", "has_bias", "fconv_time_us"])
                    writer.writeheader()
                    writer.writerow(dict(dtype="BF16", shape=SHAPE, has_bias=True, fconv_time_us=timing))
            key = ("BF16", sweep.parse_shape(SHAPE), True)
            rows, columns, imported = sweep.load_existing_rows(root, include_legacy=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[key]["fconv_time_us"], "9")
            self.assertEqual(len(imported), 2)
            sweep.save_rows(list(rows.values()), root, (), columns)
            # Later legacy files cannot supersede the authoritative stable CSV.
            latest = root / "20261028_121106_724866Z/shapes_BF16.csv"
            latest.parent.mkdir()
            self.make_csv(latest, [dict(dtype="BF16", shape=SHAPE, has_bias=False)])
            saved, _, imported = sweep.load_existing_rows(root, include_legacy=True)
            self.assertEqual(set(saved), {key})
            self.assertEqual(saved[key]["fconv_time_us"], "9")
            self.assertEqual(imported, [])

    def test_explicit_output_directory_does_not_import_child_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "20261026_121106_724866Z/shapes_BF16.csv"
            path.parent.mkdir()
            self.make_csv(path, [dict(dtype="BF16", shape=SHAPE)])
            self.assertEqual(sweep.load_existing_rows(root), ({}, {}, []))

    def test_single_technique_columns_have_no_baseline_comparisons(self):
        expected = {
            "conv3d_ops_nn": ("conv3d_ops_nn_tflops", "conv3d_ops_nn_time_us"),
            "fconv": ("fconv_tflops", "fconv_time_us"),
            "conv3d_catlass": ("conv3d_catlass_tflops", "conv3d_catlass_time_us"),
            "conv3d_ascendc": ("conv3d_ascendc_tflops", "conv3d_ascendc_time_us"),
        }
        for technique, measurements in expected.items():
            with self.subTest(technique=technique):
                columns = sweep.result_columns({technique}, "BF16")
                self.assertTrue(set(measurements) <= set(columns))
                self.assertNotIn("speedup", columns)
                self.assertFalse(any(column.endswith("_speedup") for column in columns))
                self.assertFalse(set(sweep.ERROR_COLUMNS) & set(columns))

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
                self.assertEqual(sweep.main([str(path), "--exe", str(exe), "--fconv"]), 0)
                run.assert_not_called()
            self.assertIn("[1/1]", output.getvalue())
            self.assertNotIn("SKIPPED:", output.getvalue())
            self.assertNotIn("Speedup:", output.getvalue())
            self.assertNotIn("FAILED:", output.getvalue())
            manifest = json.loads(next(root.rglob("run.json")).read_text())
            self.assertEqual(manifest["runs"][0]["skip_reason"], "fconv skipped: direct_cin_unaligned")
            self.assertIsNone(manifest["runs"][0]["error"])
            with next(root.rglob("shapes_BF16.csv")).open() as handle:
                self.assertNotIn("speedup", next(csv.DictReader(handle)))
            self.assertIn("SKIPPED: fconv skipped: direct_cin_unaligned",
                          next(root.rglob("sweep.log")).read_text())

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

    def test_plugin_only_unsupported_case_has_a_real_skip_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "benchmark"
            exe.write_text("#!/bin/sh\nexit 99\n")
            exe.chmod(0o755)
            source = root / "input.csv"
            self.make_csv(source, [{"dtype": "FP32", "shape": SHAPE, "has_bias": True}])
            with patch.dict(os.environ, {"COMMIT_LABEL": "skip-plugin"}, clear=True), \
                 patch.object(artifact_paths, "REPO_DIR", root), \
                 patch.object(sweep.subprocess, "run") as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sweep.main([str(source), "--exe", str(exe), "--catlass"]), 0)
                run.assert_not_called()
            manifest = json.loads(next(root.rglob("run.json")).read_text())
            self.assertEqual(manifest["runs"][0]["skip_reason"],
                             "conv3d_catlass skipped: FP32 is not available")
            log = next(root.rglob("sweep.log")).read_text()
            self.assertIn("SKIPPED: conv3d_catlass skipped: FP32 is not available", log)
            self.assertNotIn("None", log)


    def run_fixture(self, body, rows, *, catlass=False, extra_flags=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'test_aclnn_fconv'
            exe.write_text(
                f'#!{sys.executable}\n'
                'import sys\n'
                'if sys.argv[-1].startswith("--preprocess-only="):\n'
                '    assert sys.argv[5] in ("--bias", "--no-bias")\n'
                '    assert sys.argv[6] == "--fconv" and len(sys.argv) == 8\n'
                '    print("Fconv preprocessing time: 0.002 ms")\n'
                '    sys.exit(0)\n'
                + body
            )
            exe.chmod(0o755)
            source = root / 'input.csv'
            self.make_csv(source, rows)
            with patch.dict(os.environ, {'COMMIT_LABEL': 'stats'}, clear=True), \
                 patch.object(artifact_paths, 'REPO_DIR', root), \
                 contextlib.redirect_stdout(io.StringIO()):
                status = sweep.main([str(source), '--exe', str(exe), '--ops-nn', '--fconv'] +
                                    (['--catlass'] if catlass else []) + list(extra_flags))
            results = {}
            for path in root.rglob('shapes_*.csv'):
                with path.open() as handle:
                    reader = csv.DictReader(handle)
                    results[path.stem] = (reader.fieldnames, list(reader))
            manifest = json.loads(next(root.rglob('run.json')).read_text())
            log = next(root.rglob('sweep.log')).read_text()
            return status, results, manifest, log

    def test_new_backends_keep_independent_metrics_and_columns(self):
        for backend in ("conv3d_ascendc", "conv3d_catlass"):
            optional = (f"  {backend} time: 0.010 ms\n  {backend} TFLOP/s: 3\n"
                        f"  {backend} error statistics: elements=18, nonfinite errors=0, mean abs error=2, variance abs error=3, "
                        "abs error < 1e-3=25%, abs error < 1e-2=50%, abs error < 1e-1=75%\n")
            status, results, manifest, _ = self.run_fixture(
                f"print({(self.fixture_output()+optional)!r})\n",
                [dict(dtype="BF16", shape=SHAPE, has_bias=True)], extra_flags=["--" + backend.removeprefix("conv3d_")])
            self.assertEqual(status, 0)
            fields, rows = results["shapes_BF16"]
            self.assertIn(f"{backend}_time_us", fields)
            self.assertEqual(float(rows[0][f"{backend}_time_us"]), 10)
            self.assertEqual(float(rows[0][f"{backend}_speedup"]), 1.5)
            self.assertEqual(float(rows[0]["speedup"]), 3)
            self.assertIn("--" + backend.removeprefix("conv3d_"), manifest["runs"][0]["command"])
            self.assertTrue(manifest[backend])
            other = "conv3d_catlass" if backend == "conv3d_ascendc" else "conv3d_ascendc"
            self.assertNotIn(f"{other}_time_us", fields)

    def test_optional_failure_preserves_other_backend_and_fconv(self):
        output = (self.fixture_output() + "  conv3d_ascendc execution error: missing plugin\n"
                  "  conv3d_catlass time: 0.010 ms\n  conv3d_catlass TFLOP/s: 3\n"
                  "  conv3d_catlass error statistics: elements=18, nonfinite errors=0, mean abs error=0, variance abs error=0, "
                  "abs error < 1e-3=100%, abs error < 1e-2=100%, abs error < 1e-1=100%\n")
        status, results, manifest, _ = self.run_fixture(
            f"print({output!r})\nraise SystemExit({500001 % 256})\n",
            [dict(dtype="BF16", shape=SHAPE)], extra_flags=["--ascendc", "--catlass"])
        self.assertEqual(status, 1)
        row = results["shapes_BF16"][1][0]
        self.assertEqual(float(row["fconv_time_us"]), 5)
        self.assertEqual(float(row["conv3d_catlass_time_us"]), 10)
        self.assertEqual(row["conv3d_ascendc_time_us"], "")
        self.assertIn("missing plugin", manifest["runs"][0]["error"])

    def test_optional_backends_skip_fp32_columns(self):
        output = self.fixture_output() + "  conv3d_ascendc FP32 is not available.\n"
        status, results, _, _ = self.run_fixture(
            f"print({output!r})\n", [dict(dtype="FP32", shape=SHAPE)],
            extra_flags=["--ascendc", "--catlass"])
        self.assertEqual(status, 0)
        fields, _ = results["shapes_FP32"]
        self.assertNotIn("conv3d_catlass_time_us", fields)
        self.assertNotIn("conv3d_ascendc_time_us", fields)

    @staticmethod
    def fixture_output(mean='0', variance='0', nonfinite=0):
        return (
            '  * conv3d_ops_nn time: 0.015 ms\n  * conv3d_ops_nn TFLOP/s: 2\n'
            '  * Fconv time: 0.005 ms\n  * Fconv TFLOP/s: 6\n'
            f'  * Fconv error statistics: elements=18, nonfinite errors={nonfinite}, '
            f'mean abs error={mean}, variance abs error={variance}, '
            'abs error < 1e-3=25%, abs error < 1e-2=50%, abs error < 1e-1=75%\n'
        )

    def test_error_statistics_parse_indentation_and_population_variance(self):
        stats = sweep.parse_error_stats(self.fixture_output('1.75', '2.1875'))
        self.assertEqual(stats, dict(elements=18, nonfinite_errors=0,
                                     mean_abs_error=1.75, variance_abs_error=2.1875,
                                     abs_error_lt_1e_3_percent=25,
                                     abs_error_lt_1e_2_percent=50,
                                     abs_error_lt_1e_1_percent=75))
        for mean, variance, count in (('nan','0',0), ('-1','0',0), ('0','-1',0),
                                     ('inf','inf',0), ('0','0',1), ('inf','inf',19)):
            with self.subTest(mean=mean, variance=variance, count=count), self.assertRaises(ValueError):
                sweep.parse_error_stats(self.fixture_output(mean, variance, count))
        for broken in (
            self.fixture_output().replace('1e-3=25%', '1e-3=nan%'),
            self.fixture_output().replace('1e-3=25%', '1e-3=-1%'),
            self.fixture_output().replace('1e-1=75%', '1e-1=101%'),
            self.fixture_output().replace('1e-3=25%', '1e-3=60%'),
        ):
            with self.assertRaises(ValueError):
                sweep.parse_error_stats(broken)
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
            self.assertEqual(float(saved[0]['abs_error_lt_1e_3_percent']), 25)
            self.assertEqual(float(saved[0]['abs_error_lt_1e_2_percent']), 50)
            self.assertEqual(float(saved[0]['abs_error_lt_1e_1_percent']), 75)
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
                       output.split('  * Fconv error statistics:')[0]):
            with self.assertRaises(ValueError):
                sweep.parse_metrics(broken,0)

    def test_catlass_metrics_and_separate_error_statistics(self):
        output = ('  conv3d_catlass time: 0.010 ms\n  conv3d_catlass TFLOP/s: 3\n'
                  '  conv3d_catlass error statistics: elements=18, nonfinite errors=0, mean abs error=2, variance abs error=3, '
                  'abs error < 1e-3=25%, abs error < 1e-2=50%, abs error < 1e-1=75%\n')
        metrics = sweep.parse_optional_metrics(output,5,"conv3d_catlass")
        self.assertEqual(metrics, dict(conv3d_catlass_tflops=3,conv3d_catlass_time_us=10,
                                      conv3d_catlass_speedup=2,conv3d_catlass_elements=18,
                                      conv3d_catlass_nonfinite_errors=0,conv3d_catlass_mean_abs_error=2,
                                      conv3d_catlass_variance_abs_error=3,
                                      conv3d_catlass_abs_error_lt_1e_3_percent=25,
                                      conv3d_catlass_abs_error_lt_1e_2_percent=50,
                                      conv3d_catlass_abs_error_lt_1e_1_percent=75))
        self.assertEqual(sweep.parse_optional_metrics('  conv3d_catlass skipped: unsupported shape',5,'conv3d_catlass'),{})
        for invalid in ('',output.replace('0.010','0'),output.replace('TFLOP/s: 3','TFLOP/s: nan')):
            with self.assertRaises(ValueError):
                sweep.parse_optional_metrics(invalid,5,"conv3d_catlass")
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
                          '  conv3d_catlass error statistics: elements=18, nonfinite errors=0, mean abs error=0, variance abs error=0, '
                          'abs error < 1e-3=100%, abs error < 1e-2=100%, abs error < 1e-1=100%\n')
        body = ('import sys\n'+f'print({output!r})\n'+
                "if '--catlass' in sys.argv and 'fp32' not in sys.argv:\n"+
                f'    print({catlass_output!r})\n')
        rows=[dict(dtype=dtype,shape=SHAPE,has_bias=bias)
              for dtype in ('FP32','BF16','FP16') for bias in (True,False)]
        for enabled in (False,True):
            status,results,manifest,_=self.run_fixture(body,rows,catlass=enabled)
            self.assertEqual(status,0)
            for dtype in ('FP32','BF16','FP16'):
                fields,saved=results['shapes_'+dtype]
                extra=enabled and dtype!='FP32'
                self.assertEqual(tuple(fields),sweep.COLUMNS+(sweep.OPTIONAL_COLUMNS["conv3d_catlass"] if extra else ()))
                if extra:
                    self.assertEqual(saved[0]['conv3d_catlass_time_us'],'10.0')
                    self.assertEqual(saved[1]['conv3d_catlass_time_us'],'')
            for run in manifest['runs']:
                self.assertEqual('--catlass' in run['command'], enabled and run['case'] in (3, 5))


if __name__ == "__main__":
    unittest.main()
