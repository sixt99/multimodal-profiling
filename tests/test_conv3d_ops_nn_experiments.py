import argparse
import ast
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import artifact_paths as paths
from analysis import analyse_end2end, find_fconv_pair, summarize_experiments
from benchmark import run_i2v


class conv3d_ops_nnExperimentsTests(unittest.TestCase):
    def test_pairing_allows_launcher_allocator_default_but_preserves_overrides(self):
        baseline = {'fconv': {'FCONV_ENABLE': '0'}}
        enabled = {'fconv': {'FCONV_ENABLE': '1',
                             'PYTORCH_NPU_ALLOC_CONF': 'expandable_segments:True'}}
        directory = Path('/runs/example')
        normalize = analyse_end2end.normalized_manifest
        self.assertEqual(normalize(baseline, directory), normalize(enabled, directory))
        self.assertEqual(normalize({}, directory), normalize(enabled, directory))
        enabled['fconv']['PYTORCH_NPU_ALLOC_CONF'] = 'expandable_segments:False'
        self.assertNotEqual(normalize(baseline, directory), normalize(enabled, directory))

    def test_pairing_treats_missing_vae_dtype_as_fp32(self):
        directory = Path('/runs/example')
        legacy = {'parameters': {}, 'environment': {}}
        explicit_fp32 = {'parameters': {}, 'environment': {'VAE_DTYPE': 'fp32'}}
        bf16 = {'parameters': {}, 'environment': {'VAE_DTYPE': 'bf16'}}
        normalize = analyse_end2end.normalized_manifest
        self.assertEqual(normalize(legacy, directory), normalize(explicit_fp32, directory))
        self.assertNotEqual(normalize(legacy, directory), normalize(bf16, directory))
        self.assertEqual(
            find_fconv_pair.experiment_identity(legacy),
            find_fconv_pair.experiment_identity(explicit_fp32),
        )
        self.assertNotEqual(
            find_fconv_pair.experiment_identity(legacy),
            find_fconv_pair.experiment_identity(bf16),
        )

    def test_end2end_manifest_queries(self):
        manifest = {
            'parameters': {
                'model': '/data/weights/HunyuanVideo-1.5',
                'repetition': 1,
            },
            'environment': {'VAE_DTYPE': 'bf16'},
        }
        matches = analyse_end2end.manifest_matches_queries
        self.assertTrue(matches(manifest, [('VAE_DTYPE', 'bf16')]))
        self.assertTrue(matches(manifest, [('VAE_DTYPE', 'BF16')]))
        self.assertTrue(matches(manifest, [('environment.VAE_DTYPE', 'bf16')]))
        self.assertTrue(matches(manifest, [('model', '/data/weights/HunyuanVideo-1.5')]))
        self.assertTrue(matches(manifest, [
            ('VAE_DTYPE', 'bf16'),
            ('parameters.model', '/data/weights/HunyuanVideo-1.5'),
        ]))
        self.assertFalse(matches(manifest, [('VAE_DTYPE', 'fp32')]))
        self.assertFalse(matches(manifest, [('model', '/data/weights/Wan')]))
        self.assertTrue(matches({'parameters': {}}, [('VAE_DTYPE', 'fp32')]))
        self.assertFalse(matches({'parameters': {}}, [('VAE_DTYPE', 'bf16')]))

    def test_end2end_query_filters_runs_and_dtype_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_old'
            self.make_run(source, '20261012_150721_662445Z', 0, 30)
            self.make_run(source, '20261012_151555_411680Z', 1, 10)
            bf16_environment = {'VAE_DTYPE': 'bf16'}
            self.make_run(source, '20261012_160721_662445Z', 0, 24,
                          environment=bf16_environment)
            self.make_run(source, '20261012_161555_411680Z', 1, 8,
                          environment=bf16_environment)

            with patch.object(sys, 'argv', [
                    'analyse_end2end', '--experiments-dir', str(source),
                    '--query', 'VAE_DTYPE=BF16',
                    '--query', 'model=/models/model',
                ]), patch.object(paths, 'REPO_DIR', root), \
                 patch.object(analyse_end2end, 'plot_comparisons'), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(analyse_end2end.main(), 0)

            self.assertIn('Matched 2 run manifest(s) before pairing', output.getvalue())
            self.assertFalse((root / 'results_old/end2end_comparison_VAE_FP32.csv').exists())
            bf16_csv = root / 'results_old/end2end_comparison_VAE_BF16.csv'
            self.assertTrue(bf16_csv.is_file())
            with bf16_csv.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['vae_dtype'], 'BF16')

    def test_all_analysis_parsers_accept_shared_directory_options(self):
        # Exercise plotting CLIs even on hosts without pandas/matplotlib.
        for name in ('analyse_traces', 'analyse_trace_histograms', 'analyse_end2end', 'summarize_experiments'):
            file = paths.REPO_DIR / 'analysis' / (name + '.py')
            tree = ast.parse(file.read_text())
            parser = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'parse_args')
            dtypes = {'FP32': 'FLOAT', 'BF16': 'BF16', 'FP16': 'FP16'}
            namespace = {'argparse': argparse, 'Path': Path, '__file__': str(file),
                         'add_conv3d_ops_nn_arguments': paths.add_conv3d_ops_nn_arguments,
                         'CLI_DTYPE_TO_PROFILER_DTYPE': dtypes, 'DEFAULT_BINS': 120,
                         'traces': SimpleNamespace(CLI_DTYPE_TO_PROFILER_DTYPE=dtypes)}
            trace_file = file.with_name('analyse_traces.py')
            trace_tree = ast.parse(trace_file.read_text())
            fallback = next(node for node in trace_tree.body if isinstance(node, ast.FunctionDef)
                            and node.name == 'add_sweep_fallback_arguments')
            exec(compile(ast.Module(body=[fallback, parser], type_ignores=[]), str(file), 'exec'), namespace)
            namespace['traces'].add_sweep_fallback_arguments = namespace['add_sweep_fallback_arguments']
            with self.subTest(script=name), patch.object(sys, 'argv', [name, '--conv3d_ops_nn-experiments-dir', '/baseline']):
                args = namespace['parse_args']()
                self.assertEqual(args.conv3d_ops_nn_experiments_dir, Path('/baseline'))
            if name != 'summarize_experiments':
                with self.subTest(script=name), patch.object(sys, 'argv', [
                        name, '--query', 'VAE_DTYPE=bf16', '--query', 'model=/models/wan'
                    ]):
                    self.assertEqual(namespace['parse_args']().query, [
                        'VAE_DTYPE=bf16', 'model=/models/wan'
                    ])
            if name in ('analyse_traces', 'analyse_trace_histograms'):
                with patch.object(sys, 'argv', [name, '--fconv-experiments-dir', '/fconv']):
                    self.assertEqual(namespace['parse_args']().fconv_experiments_dir, Path('/fconv'))
                with patch.object(sys, 'argv', [name, '--limit', '3']):
                    self.assertEqual(namespace['parse_args']().limit, 3)
                for removed in ('--show', '--no-conv3d_ops_nn', '--experiments-dir', '--paired-shapes-csv', '--print-shapes', '--print_shapes'):
                    with self.subTest(script=name, removed=removed), \
                         patch.object(sys, 'argv', [name, removed]), \
                         contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        namespace['parse_args']()
                    self.assertEqual(error.exception.code, 2)
            else:
                with patch.object(sys, 'argv', [name, '--no-conv3d_ops_nn']):
                    self.assertTrue(namespace['parse_args']().no_conv3d_ops_nn)

    def make_run(self, root, timestamp, enabled, duration=30, **extra):
        run = root / timestamp
        profiler = run / 'PROF_test/mindstudio_profiler_output'
        profiler.mkdir(parents=True)
        manifest = {
            'timestamp_utc': timestamp, 'status': 'completed', 'return_code': 0,
            'fconv': {'FCONV_ENABLE': str(enabled), 'FCONV_GIT_COMMIT': 'old' if not enabled else 'new'},
            'parameters': {'model': '/models/model', 'height': 32, 'width': 32},
            'msprof_enabled': True, 'torch_profiler_enabled': False,
            'profiler_output_directory': str(run), 'output': str(run / 'output.mp4'),
            'executed_command': ['msprof', f'--output={run}', f'--application=python --run-manifest {run}/run.json'],
        }
        manifest.update(extra)
        (run / 'run.json').write_text(json.dumps(manifest))
        (run / 'output.mp4').write_bytes(b'video')
        with (profiler / 'op_summary_test.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=['Op Name', 'OP Type', 'Input Shapes', 'Output Shapes', 'Task Duration(us)'])
            writer.writeheader()
            kernel = 'Fconv' if enabled else 'Conv3DV2'
            writer.writerow({'Op Name': kernel, 'OP Type': kernel,
                             'Input Shapes': '1,32,1,32,12;32,32,1,1,1;32',
                             'Output Shapes': '1,32,1,32,12', 'Task Duration(us)': duration})
        return run

    def test_routing_and_conv3d_ops_nn_skip_ignore_fconv_revision(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, 'REPO_DIR', Path(tmp)):
            with patch.dict(os.environ, {'FCONV_ENABLE': '0', 'COMMIT_LABEL': '../unused'}, clear=True):
                self.assertEqual(paths.run_experiments_dir(), Path(tmp) / 'experiments_conv3d_ops_nn')
            with patch.dict(os.environ, {'FCONV_ENABLE': '1', 'COMMIT_LABEL': 'abc'}, clear=True):
                self.assertEqual(paths.run_experiments_dir(), Path(tmp) / 'experiments_abc')
            conv3d_ops_nn = self.make_run(Path(tmp) / 'experiments_conv3d_ops_nn', '20261012_150721_662445Z', 0)
            identity = run_i2v.experiment_identity(
                parameters={'model': '/models/model', 'height': 32, 'width': 32},
                msprof_enabled=True, torch_profiler_enabled=False,
                fconv_environment={'FCONV_ENABLE': '0', 'FCONV_GIT_COMMIT': 'new'})
            self.assertEqual(run_i2v.find_completed_run(conv3d_ops_nn.parent, identity), conv3d_ops_nn / 'run.json')
            changed = dict(identity, parameters={**identity['parameters'], 'width': 64})
            self.assertIsNone(run_i2v.find_completed_run(conv3d_ops_nn.parent, changed))

    def test_discovery_deduplicates_roots_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_abc'
            source.mkdir()
            conv3d_ops_nn = root / 'experiments_conv3d_ops_nn'
            conv3d_ops_nn.mkdir()
            (conv3d_ops_nn / 'op_summary_test.csv').touch()
            self.assertEqual(paths.analysis_roots(source), [source, conv3d_ops_nn])
            self.assertEqual(paths.analysis_roots(source, include_conv3d_ops_nn=False), [source])
            self.assertEqual(paths.analysis_roots(conv3d_ops_nn), [conv3d_ops_nn])
            self.assertEqual(len(paths.discover_files([root, conv3d_ops_nn], 'op_summary*.csv')), 1)
            with self.assertRaises(FileNotFoundError):
                paths.analysis_roots(source, root / 'missing')

    def test_failed_or_running_experiments_are_not_comparison_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conv3d_ops_nn = self.make_run(root, '20261012_150721_662445Z', 0)
            failed = self.make_run(root, '20261012_151555_411680Z', 1, status='failed', return_code=1)
            self.make_run(root, '20261012_151556_411680Z', 1, status='running', return_code=None)
            self.assertEqual([run.directory for run in analyse_end2end.discover_runs(root)], [conv3d_ops_nn])
            with patch.object(sys, 'argv', ['find_fconv_pair', str(conv3d_ops_nn), '--no-conv3d_ops_nn']), \
                 contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(find_fconv_pair.main(), 1)
            self.assertNotIn(str(failed), out.getvalue())

    def test_cross_folder_pairing_preserves_recorded_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_old'
            conv3d_ops_nn = self.make_run(source, '20261012_150721_662445Z', 0, 30)
            fconv = self.make_run(source, '20261012_151555_411680Z', 1, 10)
            content = (conv3d_ops_nn / 'run.json').read_bytes()
            moved = root / 'experiments_conv3d_ops_nn' / conv3d_ops_nn.name
            moved.parent.mkdir()
            conv3d_ops_nn.rename(moved)
            self.assertFalse(conv3d_ops_nn.exists())
            self.assertTrue(fconv.exists())
            self.assertEqual((moved / 'run.json').read_bytes(), content)
            runs = [run for directory in paths.analysis_roots(source) for run in analyse_end2end.discover_runs(directory)]
            self.assertEqual(len(runs), 2)
            self.assertEqual(runs[0].match_key, runs[1].match_key)
            with contextlib.redirect_stdout(io.StringIO()):
                rows = analyse_end2end.build_comparisons(runs, source)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['run'], f'../experiments_conv3d_ops_nn/{conv3d_ops_nn.name}')
            self.assertAlmostEqual(rows[0]['end2end_speedup'], 3)
            with patch.object(sys, 'argv', ['analyse_end2end', '--experiments-dir', str(source)]), \
                 patch.object(paths, 'REPO_DIR', root), patch.object(analyse_end2end, 'plot_comparisons'), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analyse_end2end.main(), 0)
            self.assertTrue((root / 'results_old/end2end_comparison_VAE_FP32.csv').is_file())
            report = (root / 'results_old/report_end2end_VAE_FP32.txt').read_text()
            self.assertIn('VAE dtype: FP32', report)
            self.assertIn('Matched pair 1:', report)
            self.assertIn('Matched 1 before/after run pair(s)', report)
            with patch.object(sys, 'argv', ['find_fconv_pair', str(fconv)]), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(find_fconv_pair.main(), 0)
            self.assertEqual(out.getvalue().strip(), str(moved))
            with patch.object(sys, 'argv', ['find_fconv_pair', str(moved), '--experiments-dir', str(source)]), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(find_fconv_pair.main(), 0)
            self.assertEqual(out.getvalue().strip(), str(fconv))
            with patch.object(sys, 'argv', ['summarize_experiments', '--experiments-dir', str(source)]), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(summarize_experiments.main(), 0)
            self.assertIn(str(moved), out.getvalue())
            self.assertIn(str(fconv), out.getvalue())

    def test_end2end_outputs_are_split_by_vae_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_old'
            self.make_run(source, '20261012_150721_662445Z', 0, 30)
            self.make_run(source, '20261012_151555_411680Z', 1, 10)
            bf16_environment = {'VAE_DTYPE': 'bf16'}
            self.make_run(source, '20261012_160721_662445Z', 0, 24,
                          environment=bf16_environment)
            self.make_run(source, '20261012_161555_411680Z', 1, 8,
                          environment=bf16_environment)

            with patch.object(sys, 'argv', ['analyse_end2end', '--experiments-dir', str(source)]), \
                 patch.object(paths, 'REPO_DIR', root), \
                 patch.object(analyse_end2end, 'plot_comparisons'), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analyse_end2end.main(), 0)

            for dtype in ('FP32', 'BF16'):
                csv_path = root / f'results_old/end2end_comparison_VAE_{dtype}.csv'
                report_path = root / f'results_old/report_end2end_VAE_{dtype}.txt'
                with csv_path.open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]['vae_dtype'], dtype)
                self.assertIn(f'VAE dtype: {dtype}', report_path.read_text())
                self.assertIn('Matched 1 before/after run pair(s)', report_path.read_text())



if __name__ == '__main__':
    unittest.main()
