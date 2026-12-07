import argparse
import ast
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import artifact_paths as paths
from analysis import analyse_end2end
from analysis.manifest_query import artifact_matches_queries, parse_queries


class ArtifactPathsTests(unittest.TestCase):
    def test_default_label_uses_sibling_fconv_checkout(self):
        repo = Path('/workspace/multimodal-profiling')
        with patch.dict(os.environ, {}, clear=True), patch.object(paths, 'REPO_DIR', repo), \
             patch.object(paths.subprocess, 'check_output', return_value='657c3da35ee0\n') as git:
            self.assertEqual(paths.experiments_dir(), repo / 'experiments_657c3da35ee0')
            self.assertEqual(git.call_args.args[0], [
                'git', '-C', '/workspace/ops-nn-fconv-9.1.0', 'rev-parse', '--short=12', 'HEAD',
            ])

    def test_analysis_label_is_independent_of_run_mode(self):
        for enabled in ("0", "1"):
            with patch.dict(os.environ, {"COMMIT_LABEL": "snake-abc123", "FCONV_ENABLE": enabled}, clear=True):
                self.assertEqual(paths.experiments_dir().name, "experiments_snake-abc123")

    def test_full_sha_and_source_checkout_use_same_label(self):
        sha = "a" * 40
        with patch.dict(os.environ, {"FCONV_GIT_COMMIT": sha}, clear=True):
            self.assertEqual(paths.commit_label(), sha[:12])
        with patch.dict(os.environ, {"FCONV_SOURCE_PATH": "/source"}, clear=True):
            with patch.object(paths.subprocess, "check_output", return_value=sha[:12] + "\n") as git:
                self.assertEqual(paths.commit_label(), sha[:12])
                self.assertIn("/source", git.call_args.args[0])

    def test_results_follow_old_dataset_not_current_commit(self):
        with patch.dict(os.environ, {"COMMIT_LABEL": "new"}, clear=True):
            self.assertEqual(paths.results_dir(Path("experiments_old")).name, "results_old")
            self.assertEqual(paths.results_dir(Path("experiments")).name, "results")

    def test_unsafe_labels_rejected(self):
        for label in ("../other", "a/b", "/tmp/foo", "a b"):
            with patch.dict(os.environ, {"COMMIT_LABEL": label}, clear=True):
                with self.assertRaises(ValueError):
                    paths.experiments_dir()

    def test_end2end_writes_to_dataset_directory_without_content_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            experiments = root / "experiments_old"
            experiments.mkdir()
            with patch.object(paths, "REPO_DIR", root), patch.object(sys, "argv", ["analyse_end2end", "--experiments-dir", str(experiments)]):
                self.assertEqual(analyse_end2end.main(), 0)
            output = root / "results_old" / "end2end_comparison_VAE_FP32.csv"
            report = root / "results_old" / "report_end2end_VAE_FP32.txt"
            with output.open() as handle:
                columns = next(csv.reader(handle))
            self.assertIn("end2end_speedup", columns)
            self.assertIn("non_convolution_difference_%", columns)
            self.assertIn("vae_dtype", columns)
            self.assertEqual(report.read_text().splitlines()[0], "VAE dtype: FP32")
            self.assertTrue((root / "results_old/end2end_comparison_VAE_BF16.csv").is_file())
            self.assertTrue((root / "results_old/report_end2end_VAE_BF16.txt").is_file())
            self.assertFalse(any("commit" in column for column in columns))
            self.assertEqual(
                report.read_text(),
                "VAE dtype: FP32\nMatched 0 before/after run pair(s)\n",
            )
            self.assertFalse((root / "results").exists())

    def test_shapes_flag_keeps_explicit_paths_and_default_sentinel(self):
        # Exercise the actual CLI parser without requiring plotting dependencies.
        filename = paths.REPO_DIR / "analysis/analyse_traces.py"
        tree = ast.parse(filename.read_text())
        parser = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
        namespace = {
            "argparse": argparse, "Path": Path, "__file__": str(filename),
            "add_conv3d_ops_nn_arguments": paths.add_conv3d_ops_nn_arguments,
            "CLI_DTYPE_TO_PROFILER_DTYPE": {"FP32": "FLOAT", "BF16": "BF16", "FP16": "FP16"},
        }
        fallback = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "add_sweep_fallback_arguments")
        exec(compile(ast.Module(body=[fallback, parser], type_ignores=[]), str(filename), "exec"), namespace)
        with patch.object(sys, "argv", ["analyse_traces"]):
            self.assertIs(namespace["parse_args"]().shapes_csv, True)
        with patch.object(sys, "argv", ["analyse_traces", "--shapes-csv"]):
            self.assertIs(namespace["parse_args"]().shapes_csv, True)
        with patch.object(sys, "argv", ["analyse_traces", "--shapes-csv", "custom.csv"]):
            self.assertEqual(namespace["parse_args"]().shapes_csv, Path("custom.csv"))
        with patch.object(sys, "argv", ["analyse_traces", "--limit", "7"]):
            self.assertEqual(namespace["parse_args"]().limit, 7)
        with patch.object(sys, "argv", [
            "analyse_traces", "--query", "VAE_DTYPE=bf16",
            "--query", "model=/models/wan",
        ]):
            self.assertEqual(namespace["parse_args"]().query, [
                "VAE_DTYPE=bf16", "model=/models/wan",
            ])
        with patch.object(sys, "argv", ["analyse_traces", "--limit", "0"]), \
             self.assertRaises(SystemExit):
            namespace["parse_args"]()

    def test_discover_files_limit_applies_per_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first"
            second = Path(tmp) / "second"
            first.mkdir()
            second.mkdir()
            for root in (first, second):
                for name in ("b.csv", "a.csv"):
                    (root / name).touch()
            self.assertEqual(
                paths.discover_files([first, second], "*.csv", limit_per_root=1),
                [first / "a.csv", second / "a.csv"],
            )

    def test_manifest_query_filters_before_per_root_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, dtype in enumerate(("fp32", "bf16", "bf16")):
                run = root / f"run-{index}"
                trace = run / "PROF_test" / "op_summary.csv"
                trace.parent.mkdir(parents=True)
                trace.touch()
                (run / "run.json").write_text(json.dumps({
                    "environment": {"VAE_DTYPE": dtype},
                    "parameters": {"model": "/models/wan"},
                }))
            queries = parse_queries(["VAE_DTYPE=BF16", "model=/models/wan"])
            selected = paths.discover_files(
                [root], "op_summary*.csv", limit_per_root=1,
                include=lambda path: artifact_matches_queries(path, queries),
            )
            self.assertEqual(selected, [
                (root / "run-1/PROF_test/op_summary.csv").resolve()
            ])


if __name__ == "__main__":
    unittest.main()
