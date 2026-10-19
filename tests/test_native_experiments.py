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


class NativeExperimentsTests(unittest.TestCase):
    def test_all_analysis_parsers_accept_shared_directory_options(self):
        # Exercise plotting CLIs even on hosts without pandas/matplotlib.
        for name in ('analyse_traces', 'analyse_trace_histograms', 'analyse_end2end', 'summarize_experiments'):
            file = paths.REPO_DIR / 'analysis' / (name + '.py')
            tree = ast.parse(file.read_text())
            parser = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'parse_args')
            dtypes = {'FP32': 'FLOAT', 'BF16': 'BF16', 'FP16': 'FP16'}
            namespace = {'argparse': argparse, 'Path': Path, '__file__': str(file),
                         'add_native_arguments': paths.add_native_arguments,
                         'CLI_DTYPE_TO_PROFILER_DTYPE': dtypes, 'DEFAULT_BINS': 150,
                         'traces': SimpleNamespace(CLI_DTYPE_TO_PROFILER_DTYPE=dtypes)}
            exec(compile(ast.Module(body=[parser], type_ignores=[]), str(file), 'exec'), namespace)
            with self.subTest(script=name), patch.object(sys, 'argv', [name, '--native-experiments-dir', '/baseline']):
                args = namespace['parse_args']()
                self.assertEqual(args.native_experiments_dir, Path('/baseline'))
            if name in ('analyse_traces', 'analyse_trace_histograms'):
                with patch.object(sys, 'argv', [name, '--fconv-experiments-dir', '/fconv']):
                    self.assertEqual(namespace['parse_args']().fconv_experiments_dir, Path('/fconv'))
                for removed in ('--show', '--no-native', '--experiments-dir', '--paired-shapes-csv', '--print-shapes', '--print_shapes'):
                    with self.subTest(script=name, removed=removed), \
                         patch.object(sys, 'argv', [name, removed]), \
                         contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        namespace['parse_args']()
                    self.assertEqual(error.exception.code, 2)
            else:
                with patch.object(sys, 'argv', [name, '--no-native']):
                    self.assertTrue(namespace['parse_args']().no_native)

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

    def test_routing_and_native_skip_ignore_fconv_revision(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, 'REPO_DIR', Path(tmp)):
            with patch.dict(os.environ, {'FCONV_ENABLE': '0', 'COMMIT_LABEL': '../unused'}, clear=True):
                self.assertEqual(paths.run_experiments_dir(), Path(tmp) / 'experiments_native')
            with patch.dict(os.environ, {'FCONV_ENABLE': '1', 'COMMIT_LABEL': 'abc'}, clear=True):
                self.assertEqual(paths.run_experiments_dir(), Path(tmp) / 'experiments_abc')
            native = self.make_run(Path(tmp) / 'experiments_native', '20261012_150721_662445Z', 0)
            identity = run_i2v.experiment_identity(
                parameters={'model': '/models/model', 'height': 32, 'width': 32},
                msprof_enabled=True, torch_profiler_enabled=False,
                fconv_environment={'FCONV_ENABLE': '0', 'FCONV_GIT_COMMIT': 'new'})
            self.assertEqual(run_i2v.find_completed_run(native.parent, identity), native / 'run.json')
            changed = dict(identity, parameters={**identity['parameters'], 'width': 64})
            self.assertIsNone(run_i2v.find_completed_run(native.parent, changed))

    def test_discovery_deduplicates_roots_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_abc'
            source.mkdir()
            native = root / 'experiments_native'
            native.mkdir()
            (native / 'op_summary_test.csv').touch()
            self.assertEqual(paths.analysis_roots(source), [source, native])
            self.assertEqual(paths.analysis_roots(source, include_native=False), [source])
            self.assertEqual(paths.analysis_roots(native), [native])
            self.assertEqual(len(paths.discover_files([root, native], 'op_summary*.csv')), 1)
            with self.assertRaises(FileNotFoundError):
                paths.analysis_roots(source, root / 'missing')

    def test_failed_or_running_experiments_are_not_comparison_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = self.make_run(root, '20261012_150721_662445Z', 0)
            failed = self.make_run(root, '20261012_151555_411680Z', 1, status='failed', return_code=1)
            self.make_run(root, '20261012_151556_411680Z', 1, status='running', return_code=None)
            self.assertEqual([run.directory for run in analyse_end2end.discover_runs(root)], [native])
            with patch.object(sys, 'argv', ['find_fconv_pair', str(native), '--no-native']), \
                 contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(find_fconv_pair.main(), 1)
            self.assertNotIn(str(failed), out.getvalue())

    def test_cross_folder_pairing_preserves_recorded_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_old'
            native = self.make_run(source, '20261012_150721_662445Z', 0, 30)
            fconv = self.make_run(source, '20261012_151555_411680Z', 1, 10)
            content = (native / 'run.json').read_bytes()
            moved = root / 'experiments_native' / native.name
            moved.parent.mkdir()
            native.rename(moved)
            self.assertFalse(native.exists())
            self.assertTrue(fconv.exists())
            self.assertEqual((moved / 'run.json').read_bytes(), content)
            runs = [run for directory in paths.analysis_roots(source) for run in analyse_end2end.discover_runs(directory)]
            self.assertEqual(len(runs), 2)
            self.assertEqual(runs[0].match_key, runs[1].match_key)
            with contextlib.redirect_stdout(io.StringIO()):
                rows = analyse_end2end.build_comparisons(runs, source)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['run'], f'../experiments_native/{native.name}')
            self.assertAlmostEqual(rows[0]['end2end_speedup'], 3)
            with patch.object(sys, 'argv', ['analyse_end2end', '--experiments-dir', str(source)]), \
                 patch.object(paths, 'REPO_DIR', root), patch.object(analyse_end2end, 'plot_comparisons'), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(analyse_end2end.main(), 0)
            self.assertTrue((root / 'results_old/end2end_comparison.csv').is_file())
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

    def test_legacy_disabled_dtype_cast_pairs_with_omitted_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'experiments_657c3da35ee0'
            native = self.make_run(root / 'experiments_native', '20261007_172624_967608Z', 0, 30)
            fconv = self.make_run(source, '20261019_105229_853274Z', 1, 10)
            before = json.loads((native / 'run.json').read_text())
            before['fconv']['FCONV_ALLOW_DTYPE_CAST'] = '0'
            old_path = f'/workspace/multimodal-profiling/results/{native.name}'
            before['output'] = old_path + '/output.mp4'
            before['profiler_output_directory'] = old_path
            before['executed_command'] = ['msprof', '--output=' + old_path,
                                          '--application=python --run-manifest ' + old_path + '/run.json']
            after = json.loads((fconv / 'run.json').read_text())
            after['parameters'].update(model_class_name=None, negative_prompt=None,
                                       extra_body=None, keep_msprof_output=False)
            after['fconv'].update(FCONV_LOG_SHAPES=None, FCONV_STRICT_SHAPES=None)
            for run, manifest in ((native, before), (fconv, after)):
                (run / 'run.json').write_text(json.dumps(manifest))
            original_manifests = [(run / 'run.json').read_bytes() for run in (native, fconv)]
            before_key = analyse_end2end.normalized_manifest(before, native)
            self.assertEqual(before_key, analyse_end2end.normalized_manifest(after, fconv))
            # An enabled cast or a different allocator must remain a different experiment.
            after['fconv']['FCONV_ALLOW_DTYPE_CAST'] = '1'
            self.assertNotEqual(before_key, analyse_end2end.normalized_manifest(after, fconv))
            after['fconv'].pop('FCONV_ALLOW_DTYPE_CAST')
            after['fconv']['PYTORCH_NPU_ALLOC_CONF'] = 'expandable_segments:True'
            self.assertNotEqual(before_key, analyse_end2end.normalized_manifest(after, fconv))
            with patch.object(sys, 'argv', ['analyse_end2end', '--experiments-dir', str(source)]), \
                 patch.object(paths, 'REPO_DIR', root), patch.object(analyse_end2end, 'plot_comparisons'), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(analyse_end2end.main(), 0)
            self.assertIn('Matched 1 before/after run pair(s)', out.getvalue())
            with (root / 'results_657c3da35ee0/end2end_comparison.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]['end2end_speedup']), 3)
            self.assertEqual(original_manifests, [(run / 'run.json').read_bytes() for run in (native, fconv)])



if __name__ == '__main__':
    unittest.main()
