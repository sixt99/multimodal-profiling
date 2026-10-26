import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import run_i2v


class RunArtifactsTests(unittest.TestCase):
    def test_cleanup_preserves_all_summary_names_accepted_by_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiler = root / 'PROF_test'
            profiler.mkdir()
            for name in ('op_summary.csv', 'op_summary_test.csv', 'unneeded.json'):
                (profiler / name).write_text('data')
            deleted, preserved = run_i2v.clean_msprof_output(root)
            self.assertEqual((deleted, preserved), (1, 2))
            self.assertTrue((profiler / 'op_summary.csv').is_file())
            self.assertTrue((profiler / 'op_summary_test.csv').is_file())

    def make_run(self, root, msprof=True):
        run = root / 'run'
        run.mkdir()
        manifest = {'status': 'completed', 'parameters': {}, 'msprof_enabled': msprof,
                    'fconv': {'FCONV_ENABLE': '0'}}
        (run / 'run.json').write_text(json.dumps(manifest))
        (run / 'output.mp4').write_bytes(b'video')
        if msprof:
            trace = run / 'PROF_test/mindstudio_profiler_output/op_summary_test.csv'
            trace.parent.mkdir(parents=True)
            trace.write_text('header\n')
        return run, manifest

    def test_complete_runs_are_preserved(self):
        for msprof in (False, True):
            with self.subTest(msprof=msprof), tempfile.TemporaryDirectory() as tmp:
                run, _ = self.make_run(Path(tmp), msprof)
                self.assertFalse(run_i2v.remove_incomplete_run(run, msprof=msprof))
                self.assertTrue(run.exists())

    def test_each_missing_artifact_removes_only_that_run(self):
        for name in ('run.json', 'output.mp4', 'op_summary_test.csv'):
            with self.subTest(artifact=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run, _ = self.make_run(root)
                other = root / 'other'
                other.mkdir()
                next(run.rglob(name)).unlink()
                with contextlib.redirect_stderr(io.StringIO()) as log:
                    self.assertTrue(run_i2v.remove_incomplete_run(run, msprof=True))
                self.assertIn('Removing incomplete experiment', log.getvalue())
                self.assertFalse(run.exists())
                self.assertTrue(other.exists())

    def test_unrelated_csv_does_not_satisfy_msprof_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = self.make_run(Path(tmp), msprof=False)
            (run / 'other.csv').touch()
            self.assertEqual(run_i2v.missing_run_artifacts(run, msprof=True), ['op_summary*.csv'])

    def test_incomplete_completed_run_is_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, manifest = self.make_run(root)
            identity = run_i2v.experiment_identity(parameters={}, msprof_enabled=True,
                                                  torch_profiler_enabled=False, fconv_environment=manifest['fconv'])
            self.assertEqual(run_i2v.find_completed_run(root, identity), run / 'run.json')
            (run / 'output.mp4').unlink()
            self.assertIsNone(run_i2v.find_completed_run(root, identity))
            self.assertTrue(run.exists())  # Existing history is not deleted by a skip lookup.

    def test_missing_vae_dtype_is_fp32_for_skip_identity(self):
        legacy = run_i2v.experiment_identity(
            parameters={}, msprof_enabled=True, torch_profiler_enabled=False,
            fconv_environment={'FCONV_ENABLE': '0'},
        )
        explicit_fp32 = run_i2v.experiment_identity(
            parameters={}, msprof_enabled=True, torch_profiler_enabled=False,
            fconv_environment={'FCONV_ENABLE': '0'}, vae_dtype='fp32',
        )
        bf16 = run_i2v.experiment_identity(
            parameters={}, msprof_enabled=True, torch_profiler_enabled=False,
            fconv_environment={'FCONV_ENABLE': '0'}, vae_dtype='bf16',
        )
        self.assertEqual(legacy, explicit_fp32)
        self.assertNotEqual(legacy, bf16)

    def test_runner_returns_failure_after_removing_incomplete_experiment(self):
        for complete in (False, True, 'launch-error'):
            with self.subTest(complete=complete), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model = root / 'model'
                model.mkdir()
                runner = root / 'runner.py'
                runner.touch()
                image = root / 'image.png'
                image.touch()
                experiments = root / 'experiments'
                argv = ['run_i2v', '--model', str(model), '--runner', str(runner), '--image', str(image),
                        '--prompt', 'test', '--height', '32', '--width', '32', '--num-frames', '1',
                        '--num-inference-steps', '1', '--fps', '8', '--seed', '42', '--msprof',
                        '--experiments-dir', str(experiments), '--remove-incomplete']
                def finish(*args, **kwargs):
                    if complete == 'launch-error':
                        raise FileNotFoundError('msprof not found')
                    if complete:
                        self.make_outputs(next(experiments.iterdir()))
                    return SimpleNamespace(pid=123, wait=lambda: 0, poll=lambda: 0)
                with patch.object(sys, 'argv', argv), patch.dict(os.environ, {'FCONV_ENABLE': '0'}, clear=True), \
                     patch.object(run_i2v, 'collect_hardware_metadata', return_value={}), \
                     patch.object(run_i2v.subprocess, 'Popen', side_effect=finish), \
                     patch.object(run_i2v, 'terminate_process_group'), \
                     contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    expected = 2 if complete == 'launch-error' else (0 if complete else 1)
                    self.assertEqual(run_i2v.main(), expected)
                self.assertEqual(len(list(experiments.iterdir())), 1 if complete else 0)
                if complete == 'launch-error':
                    manifest = json.loads(next(experiments.glob('*/run.json')).read_text())
                    self.assertEqual(manifest['status'], 'failed')
                    self.assertEqual(manifest['return_code'], 2)
                    self.assertIn('msprof not found', manifest['error'])
                elif complete:
                    manifest = json.loads(next(experiments.glob('*/run.json')).read_text())
                    self.assertEqual(manifest['environment']['VAE_DTYPE'], 'fp32')

    def make_outputs(self, run):
        (run / 'output.mp4').write_bytes(b'video')
        trace = run / 'PROF_test/op_summary_test.csv'
        trace.parent.mkdir()
        trace.write_text('header\n')


if __name__ == '__main__':
    unittest.main()
