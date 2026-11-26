"""Exercise real CSV loading, bias pairing, exports, and plot generation."""
import contextlib
import csv
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('pandas') and importlib.util.find_spec('matplotlib'),
                     'pandas and matplotlib are required')
class TraceBiasIntegrationTests(unittest.TestCase):
    def row(self, kernel, bias, dtype, duration, width=12, blocked=False):
        x = f'1,32,1,32,{width}'
        inputs, outputs = f'{x};32,32,1,1,1', x
        formats = 'ND;ND' if kernel == 'Fconv' else 'NCDHW;NCDHW'
        if blocked:
            inputs = f'1,1,4,32,{width},8;4,2,16,8'
            outputs = f'1,1,4,32,{width},8'
            formats = 'NDC1HWC0:1;FRACTAL_Z_3D:1'
        if bias:
            inputs += ';32'
            formats += ';ND'
        return {'Op Name': kernel, 'OP Type': kernel, 'Task Duration(us)': duration,
                'Input Shapes': inputs, 'Output Shapes': outputs, 'Input Formats': formats,
                'Output Formats': 'ND', 'Input Data Types': f'{dtype};{dtype}' + (';FLOAT' if bias else ''),
                'Output Data Types': dtype}

    def make_csv(self, root):
        path = root / 'op_summary_test.csv'
        rows = []
        for dtype in ('FLOAT', 'BF16', 'FP16'):
            rows += [self.row('Conv3DV2', True, dtype, 30), self.row('Conv3DV2', True, dtype, 60),
                     self.row('Fconv', True, dtype, 10), self.row('Fconv', True, dtype, 20),
                     self.row('Conv3DV2', False, dtype, 20, blocked=True), self.row('Fconv', False, dtype, 5),
                     self.row('Conv3DV2', True, dtype, 30, width=10), self.row('Fconv', False, dtype, 10, width=10),
                     self.row('Conv3DV2', False, dtype, 30, width=8), self.row('Fconv', True, dtype, 10, width=8)]
        with path.open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_csvs_keep_both_valid_bias_pairs_and_reject_both_mismatch_directions(self):
        from analysis import analyse_traces as traces, analyse_trace_histograms as histograms
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self.make_csv(root)
            loaded, _ = traces.load_trace(path, root, {})
            self.assertEqual(len(loaded), 30)
            traces.write_shapes_snapshot(loaded, traces.SUPPORTED_DTYPES, root / 'shapes.csv')
            for dtype in traces.SUPPORTED_DTYPES:
                frame = loaded[loaded[traces.DTYPE_COL] == dtype]
                with traces.dtype_output_path(root / 'shapes.csv', dtype).open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 6)
                matched = [row for row in rows if row['speedup']]
                self.assertEqual(len(matched), 2)
                paired = {row['has_bias']: row for row in matched}
                self.assertAlmostEqual(float(paired['True']['speedup']), 3)
                self.assertAlmostEqual(float(paired['False']['speedup']), 4)
                self.assertAlmostEqual(float(paired['True']['conv3d_ops_nn_time_us']), 45)
                self.assertAlmostEqual(float(paired['True']['fconv_time_us']), 15)
                self.assertAlmostEqual(float(paired['False']['conv3d_ops_nn_time_us']), 20)
                self.assertAlmostEqual(float(paired['False']['fconv_time_us']), 5)
                self.assertEqual(sorted(histograms.paired_speedups(histograms.aggregate_shape_throughput(frame))), [3, 4])
            # Render and inspect actual scatter legends and paired offsets.
            frame = loaded[loaded[traces.DTYPE_COL] == 'FLOAT']
            with contextlib.redirect_stdout(io.StringIO()):
                traces.plot_merged_trace(frame, 1, root / 'plot.png', 'FLOAT')
            figure = traces.plt.gcf()
            main, speedup = figure.axes
            self.assertEqual(tuple(figure.get_size_inches()), (24.0, 12.0))
            self.assertIn('across 1 trace file', main.get_title())
            self.assertEqual(speedup.get_xlabel(),
                             'Arithmetic intensity (FLOPs / tensor element moved)')
            self.assertEqual([text.get_text() for text in main.get_legend().get_texts()],
                             ['ops-nn (4 points)', 'Fconv (4 points)'])
            self.assertEqual(main.texts[0].get_text(), 'HF32 MMAD limit (135.058 TFLOP/s)')
            self.assertEqual(main.lines[0].get_ydata()[0], 135.058)
            self.assertEqual(main.lines[0].get_color(), 'red')
            self.assertEqual(main.lines[0].get_linestyle(), '--')
            self.assertTrue(all(collection.get_alpha() == 0.65 for collection in main.collections))
            self.assertEqual(len(speedup.collections[0].get_offsets()), 2)
            self.assertEqual(speedup.collections[0].get_alpha(), 0.65)
            self.assertEqual(speedup.lines[0].get_linestyle(), '--')
            self.assertIn('2 paired points', speedup.get_legend().get_texts()[0].get_text())
            self.assertAlmostEqual(main.get_position().x0, speedup.get_position().x0)
            self.assertAlmostEqual(main.get_position().width, speedup.get_position().width)
            self.assertAlmostEqual(main.get_position().height, speedup.get_position().height)
            self.assertTrue((root / 'plot.png').is_file())
            traces.plt.close('all')

    def test_plot_entrypoints_read_explicit_conv3d_ops_nn_and_fconv_directories(self):
        from analysis import analyse_traces as traces, analyse_trace_histograms as histograms
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, conv3d_ops_nn = root / 'experiments_test', root / 'baseline'
            source.mkdir()
            conv3d_ops_nn.mkdir()
            original = self.make_csv(root)
            with original.open() as handle:
                rows = list(csv.DictReader(handle))
            for directory, kernel in ((source, 'Fconv'), (conv3d_ops_nn, 'Conv3DV2')):
                with (directory / 'op_summary_test.csv').open('w') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(row for row in rows if row['OP Type'] == kernel)
            argv = ['analysis', '--fconv-experiments-dir', str(source),
                    '--conv3d_ops_nn-experiments-dir', str(conv3d_ops_nn), '--dtype', 'FP32', '--output', str(root / 'plot.png')]
            with patch.object(sys, 'argv', argv), \
                 patch.object(traces, 'results_dir', return_value=root / 'results'), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(traces.main(), 0)
            with (root / 'results/shapes_FP32.csv').open() as handle:
                self.assertEqual(sum(bool(row['speedup']) for row in csv.DictReader(handle)), 2)
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(histograms.main(), 0)


if __name__ == '__main__':
    unittest.main()
