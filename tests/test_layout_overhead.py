import csv
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from analysis.layout_overhead import conv3d_ops_nn_layout_assignments, convolution_trace_shape
from analysis.trace_shapes import in_trace_comparison_scope
from analysis.analyse_end2end import (
    Run, analyze_trace, build_comparisons, comparison_row, top_convolution_shapes,
)


def row(kind, inputs, outputs, inf='NCDHW', outf='NCDHW', duration=1):
    return {'Op Name': 'aclnnConvolution_' + kind, 'OP Type': kind,
            'Input Shapes': inputs, 'Output Shapes': outputs,
            'Input Formats': inf, 'Output Formats': outf,
            'Input Data Types': ';'.join(['FLOAT'] * len(inputs.split(';'))),
            'Output Data Types': 'FLOAT', 'Device_id': '6', 'Stream ID': '2',
            'Task Duration(us)': duration}


class LayoutTests(unittest.TestCase):
    def test_top_five_rank_by_conv3d_ops_nn_time_and_aggregate_trace_files(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for kernel in ('Conv3DV2', 'Fconv', 'Fconv'):
                tasks = []
                for channels in range(1, 7):
                    shape = f'1,{channels},1,2,2'
                    tasks.extend([row(kernel, f'{shape};{channels},{channels},1,1,1', shape,
                                      'NCDHW;NCDHW',
                                      duration=100 / channels**2 if kernel == 'Conv3DV2' else channels)] * channels)
                path = Path(directory) / f'{len(paths)}.csv'
                with path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(tasks[0]))
                    writer.writeheader()
                    writer.writerows(tasks)
                paths.append(path)
            stats, durations = analyze_trace(paths[0])
            top = top_convolution_shapes(paths[:1], paths[1:],
                                         set(durations['Conv3DV2']), stats, stats)
            self.assertEqual(len(top), 5)
            self.assertEqual([entry['fconv']['count'] for entry in top], [2, 4, 6, 8, 10])
            self.assertEqual([entry['conv3d_ops_nn']['count'] for entry in top], [1, 2, 3, 4, 5])
            shares = [entry['conv3d_ops_nn']['conv_percent'] for entry in top]
            self.assertEqual(shares, sorted(shares, reverse=True))

    def test_progress_report_uses_layout_time_counts_and_full_denominators(self):
        shape = '1,32,1,32,12'
        inputs = shape + ';32,32,1,1,1'
        conversion_in = row('TransData', '1,1,4,32,12,8', shape, 'NDC1HWC0:1', duration=2)
        conv3d_ops_nn = row('Conv3DV2', inputs, shape, 'NCDHW;NCDHW', duration=4)
        conversion_out = row('TransData', shape, '1,1,4,32,12,8', 'NCDHW', 'NDC1HWC0:1', 3)
        other = row('Other', shape, shape, duration=50)
        fallback = row('Conv3DV2', inputs + ';32', shape, 'NCDHW;NCDHW;ND', duration=20)
        before = [conversion_in, conv3d_ops_nn, conversion_out, other] * 2 + [fallback]
        after = [row('Fconv', inputs, shape, 'NCDHW;NCDHW', duration=3),
                 fallback, row('Other', shape, shape, duration=100)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for enabled, tasks in enumerate((before, after)):
                profiler = root / str(enabled) / 'PROF_test'
                profiler.mkdir(parents=True)
                with (profiler / 'op_summary.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(tasks[0]))
                    writer.writeheader()
                    writer.writerows(tasks)
                runs.append(Run(profiler.parent, (profiler,), {'parameters': {'height': 32}}, enabled, 'same'))
            result = comparison_row(*runs, root)
            top = result['_top_conv_shapes'][0]
            self.assertEqual(top['conv3d_ops_nn']['count'], 2)
            self.assertEqual(top['fconv']['count'], 1)
            self.assertAlmostEqual(top['conv3d_ops_nn']['mean_ms'], .009)
            self.assertAlmostEqual(top['speedup'], 3)
            flops = 2 * 32 * 32 * 12 * 32
            self.assertAlmostEqual(top['conv3d_ops_nn']['tflops'], flops / 9e6)
            self.assertAlmostEqual(top['fconv']['tflops'], flops / 3e6)
            self.assertAlmostEqual(top['conv3d_ops_nn']['conv_percent'], 100 * 18 / 38)
            self.assertAlmostEqual(top['conv3d_ops_nn']['total_percent'], 100 * 18 / 138)
            self.assertAlmostEqual(top['fconv']['conv_percent'], 100 * 3 / 23)
            self.assertAlmostEqual(top['fconv']['total_percent'], 100 * 3 / 123)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                comparisons = build_comparisons(runs, root, max_pairs=1)
            self.assertEqual(len(comparisons), 1)
            self.assertIn('Matched pair 1:', output.getvalue())
            self.assertIn('32x? | ? steps | ? frames', output.getvalue())
            self.assertIn(
                'Matched convolution time: '
                'conv3d_ops_nn=0.018 ms, Fconv=0.003 ms, speedup=6.000x', output.getvalue())
            self.assertIn(
                'Total operation time: conv3d_ops_nn=0.138 ms, Fconv=0.123 ms, '
                'speedup=1.122x', output.getvalue())
            self.assertIn(
                'Non-convolution remainder: conv3d_ops_nn=0.100 ms, '
                'Fconv=0.100 ms, difference=0.000 ms (0.000%), '
                'Fconv/conv3d_ops_nn=1.000x', output.getvalue())
            self.assertAlmostEqual(result['non_convolution_ms'], .100)
            self.assertAlmostEqual(result['fconv_non_convolution_ms'], .100)
            self.assertAlmostEqual(result['non_convolution_difference_ms'], 0)
            self.assertAlmostEqual(result['non_convolution_difference_%'], 0)
            self.assertAlmostEqual(result['non_convolution_time_ratio'], 1)
            self.assertIn('calls=2', output.getvalue())
            self.assertIn('speedup=3.000x', output.getvalue())
            self.assertIn('(1,32,1,32,12), (32,32,1,1,1) -> (1,32,1,32,12)', output.getvalue())
            self.assertAlmostEqual(top['conv3d_ops_nn']['total_ms'], .018)
            self.assertAlmostEqual(top['fconv']['total_ms'], .003)
            self.assertIn('mean=0.009000 ms, total=0.018000 ms', output.getvalue())
            self.assertIn('mean=0.003000 ms, total=0.003000 ms', output.getvalue())
            for removed in ('Top 5 matched shapes', 'Unique convolution shapes:',
                            'Time shares use', 'TFLOP/s uses', '% of conv time'):
                self.assertNotIn(removed, output.getvalue())
            self.assertIn('13.043% of total operation time', output.getvalue())

    def test_reported_sequence(self):
        rows = [
            row('TransData_MemSet', 'N/A', 'N/A', 'N/A', 'N/A', 7.52),
            row('TransData', '32,384,3,3,3', '1296,2,16,8', 'NCDHW', 'FRACTAL_Z_3D:1', 50.76),
            row('Conv3DV2', '1,3,48,34,14,8;1296,2,16,8;32', '1,1,4,32,12,8',
                'NDC1HWC0:1;FRACTAL_Z_3D:1;ND', 'NDC1HWC0:1', 33.84),
            row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1', 'NCDHW', 8.14),
            row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1;32', '1,32,1,32,12',
                'NCDHW;NCDHW;ND', 'NCDHW', 36.96),
        ]
        # Direction resolves the boundary, and the weight conversion owns its memset.
        self.assertEqual(conv3d_ops_nn_layout_assignments(rows, [2, 4]), ({2: {0, 1, 3}, 4: set()}, set()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.csv'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            stats, shapes = analyze_trace(path)
            self.assertAlmostEqual(stats['conv3d_ops_nn_conv_ms'], sum(r['Task Duration(us)'] for r in rows) / 1000)
            blocked = ('(1,384,3,34,14) -> (32,384,3,3,3) -> (1,32,1,32,12)', True)
            self.assertAlmostEqual(shapes['Conv3DV2'][blocked], (7.52 + 50.76 + 33.84 + 8.14) / 1000)
            self.assertAlmostEqual(stats['total_ms'], sum(r['Task Duration(us)'] for r in rows) / 1000)

    def test_bias_cast_between_packing_and_strided_convolution(self):
        activation = row("TransData", "2,16,9,60,104", "2,9,1,60,104,16", "NCDHW", "NDC1HWC0:1")
        weight = row("TransData", "2240,16,1,2,2", "4,140,16,16", "NCDHW", "FRACTAL_Z_3D:1")
        cast = row("Cast", "2240", "2240", "ND", "ND")
        cast["Input Data Types"] = "DT_BF16"
        conv = row("Conv3DV2", "2,9,1,60,104,16;4,140,16,16;2240", "2,9,140,30,52,16",
                   "NDC1HWC0:1;FRACTAL_Z_3D:1;ND", "NDC1HWC0:1")
        memset = row("TransData_MemSet", "N/A", "N/A", "N/A", "N/A")
        other_stream = row("Other", "1", "1")
        other_stream["Stream ID"] = "3"
        rows = [activation, memset, other_stream, weight, cast, conv]
        assignments, ambiguous = conv3d_ops_nn_layout_assignments(rows, [5])
        self.assertEqual((assignments, ambiguous), ({5: {0, 1, 3, 4}}, set()))
        parsed = convolution_trace_shape(rows, 5, assignments[5])
        self.assertEqual(parsed, (
            "(2,16,9,60,104) -> (2240,16,1,2,2) -> (2,2240,9,30,52)", True,
        ))

        self.assertFalse(in_trace_comparison_scope(parsed[0]))

    def test_comparison_scope_keeps_padding_and_excludes_nonunit_settings(self):
        padded = "(1,32,8,8,8) -> (32,32,3,3,3) -> (1,32,8,8,8)"
        explicitly_padded = "1,32,10,10,10 32,32,3,3,3 1,32,8,8,8"
        grouped = "(1,32,8,8,8) -> (32,16,3,3,3) -> (1,32,6,6,6)"
        self.assertTrue(in_trace_comparison_scope(padded, {"Padding": "[1,1,1]"}))
        self.assertTrue(in_trace_comparison_scope(explicitly_padded))
        self.assertFalse(in_trace_comparison_scope(grouped))
        for settings in ({"Strides": "[1,1,2]"}, {"Dilation": "1,2,1"}, {"Groups": "2"}):
            self.assertFalse(in_trace_comparison_scope(padded, settings))

    def test_padded_output_channels_recovered_from_trace(self):
        rows = [
            row("TransData", "12,256,3,3,3", "864,1,16,8", "NCDHW", "FRACTAL_Z_3D:1"),
            row("Conv3DV2", "1,3,32,130,130,8;864,1,16,8;12", "1,1,2,128,128,8",
                "NDC1HWC0:1;FRACTAL_Z_3D:1;ND", "NDC1HWC0:1"),
            row("TransData", "1,1,2,128,128,8", "1,12,1,128,128", "NDC1HWC0:1", "NCDHW"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            _, shapes = analyze_trace(path)
            shape = ("(1,256,3,130,130) -> (12,256,3,3,3) -> (1,12,1,128,128)", True)
            self.assertAlmostEqual(shapes["Conv3DV2"][shape], .003)

    def test_input_and_output_conversions(self):
        rows = [row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1'),
                row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1', '1,32,1,32,12', 'NCDHW;NCDHW'),
                row('TransData', '1,32,1,32,12', '1,1,4,32,12,8', 'NCDHW', 'NDC1HWC0:1')]
        self.assertEqual(conv3d_ops_nn_layout_assignments(rows, [1]), ({1: {0, 2}}, set()))
        for key, value in [('Stream ID', '3'), ('Device_id', '0'), ('Output Formats', 'ND'),
                           ('Output Data Types', 'FLOAT16'), ('Output Shapes', '1,16,1,32,12')]:
            with self.subTest(key=key):
                changed = [dict(r) for r in rows]
                changed[0][key] = value
                self.assertEqual(conv3d_ops_nn_layout_assignments(changed, [1]), ({1: {2}}, set()))

    def test_identical_shape_convolution_barrier(self):
        conversion = row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1')
        conv = row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1', '1,32,1,32,12', 'NCDHW;NCDHW')
        self.assertEqual(conv3d_ops_nn_layout_assignments([conversion, conv, conv], [1, 2]), ({1: {0}, 2: set()}, set()))

    def test_missing_metadata_is_not_evidence(self):
        rows = [row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1'),
                row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1', '1,32,1,32,12', 'NCDHW;NCDHW')]
        del rows[0]['Output Formats']
        self.assertEqual(conv3d_ops_nn_layout_assignments(rows, [1]), ({1: set()}, set()))


if __name__ == '__main__':
    unittest.main()
