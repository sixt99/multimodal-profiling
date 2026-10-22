import ast
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

from analysis.analyse_end2end import Run, analyze_trace, comparison_row, convolution_durations
from analysis.trace_shapes import convolution_has_bias

X = '1,32,1,32,12'
W = '32,32,1,1,1'


def task(kernel, bias, duration):
    return {'Op Name': kernel, 'OP Type': kernel,
            'Input Shapes': f'{X};{W}' + (';32' if bias else ''),
            'Output Shapes': X, 'Task Duration(us)': duration}


def write_trace(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BiasPairingTests(unittest.TestCase):
    def test_end2end_keeps_both_bias_categories_and_rejects_mismatches(self):
        cases = [([True, False], [True, False]), ([True], [False]), ([False], [True])]
        for conv3d_ops_nn_biases, fconv_biases in cases:
            with self.subTest(conv3d_ops_nn=conv3d_ops_nn_biases, fconv=fconv_biases), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                runs = []
                for enabled, biases in enumerate((conv3d_ops_nn_biases, fconv_biases)):
                    directory = root / str(enabled)
                    profiler = directory / 'PROF_test'
                    profiler.mkdir(parents=True)
                    kernel = 'Fconv' if enabled else 'Conv3DV2'
                    write_trace(profiler / 'op_summary_test.csv', [task(kernel, bias, 10 if enabled else 30) for bias in biases])
                    runs.append(Run(directory, (profiler,), {'parameters': {}}, enabled, 'same'))
                if conv3d_ops_nn_biases == fconv_biases:
                    row = comparison_row(*runs, root)
                    self.assertEqual(row['unique_conv_shapes'], 2)
                    self.assertAlmostEqual(row['conv_speedup'], 3)
                    self.assertAlmostEqual(row['end2end_speedup'], 3)
                else:
                    with self.assertRaisesRegex(ValueError, 'no matching shapes and bias'):
                        comparison_row(*runs, root)

    def test_explicit_optional_bias_and_blocked_shapes(self):
        self.assertFalse(convolution_has_bias(f'{X};{W}', X))
        for absent in ('', 'N/A'):
            self.assertFalse(convolution_has_bias(f'{X};{W};{absent}', X))
        self.assertTrue(convolution_has_bias(f'"{X};{W};32"', f'"{X}"'))
        self.assertTrue(convolution_has_bias('1,3,48,34,34,8;1296,24,16,8;384', '1,1,48,32,32,8'))
        for third in ('31', X, 'garbage', '32;32'):
            with self.subTest(third=third), self.assertRaises(ValueError):
                convolution_has_bias(f'{X};{W};{third}', X)

    def test_different_bias_never_pairs_and_totals_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            before = Path(directory) / 'before.csv'
            after = Path(directory) / 'after.csv'
            write_trace(before, [task('Conv3DV2', True, 30)])
            write_trace(after, [task('Fconv', False, 6)])
            conv3d_ops_nn = convolution_durations([before])['Conv3DV2']
            fconv = convolution_durations([after])['Fconv']
            self.assertFalse(conv3d_ops_nn.keys() & fconv.keys())
            self.assertAlmostEqual(analyze_trace(before)[0]['total_ms'], .030)
            self.assertAlmostEqual(analyze_trace(after)[0]['total_ms'], .006)

    def test_same_shape_keeps_both_bias_categories_and_ignores_later_add(self):
        rows = [task('Conv3DV2', True, 30), task('Conv3DV2', False, 20),
                task('Fconv', True, 8), task('Fconv', False, 6),
                task('Add', True, 9)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.csv'
            write_trace(path, rows)
            durations = convolution_durations([path])
            conv3d_ops_nn, fconv = durations['Conv3DV2'], durations['Fconv']
            self.assertEqual(conv3d_ops_nn.keys(), fconv.keys())
            self.assertEqual(len(conv3d_ops_nn), 2)
            for key in conv3d_ops_nn:
                self.assertAlmostEqual(conv3d_ops_nn[key], .030 if key[1] else .020)
                self.assertAlmostEqual(fconv[key], .008 if key[1] else .006)
            self.assertAlmostEqual(analyze_trace(path)[0]['total_ms'], .073)

    def test_malformed_bias_is_excluded_from_pairing_not_total(self):
        bad = task('Conv3DV2', True, 30)
        bad['Input Shapes'] = f'{X};{W};31'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.csv'
            write_trace(path, [bad])
            stats, shapes = analyze_trace(path)
            self.assertFalse(shapes['Conv3DV2'])
            self.assertAlmostEqual(stats['total_ms'], .030)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "pandas is not installed")
class ThroughputBiasPairingTests(unittest.TestCase):
    def test_actual_grouping_and_csv_rows_keep_bias_separate(self):
        import numpy as np
        import pandas as pd

        # Exercise production grouping/export functions without importing the
        # plotting module (matplotlib is not needed for this regression).
        path = Path(__file__).resolve().parents[1] / "analysis/analyse_traces.py"
        tree = ast.parse(path.read_text())
        names = {"harmonic_mean", "grouped_throughput", "shape_performance"}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {"pd": pd, "np": np, "GROUP_COL": "shape", "BIAS_COL": "has_bias",
                     "KERNEL_COL": "kernel", "SUPPORTED_KERNELS": ("Conv3DV2", "Fconv"),
                     "CONV3D_OPS_NN_KERNEL_NAME": "Conv3DV2", "FCONV_KERNEL_NAME": "Fconv",
                     "dtype_display_name": lambda dtype: dtype}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        rows = [{"shape": "same", "kernel": "Conv3DV2", "has_bias": True, "tflops": 2.0},
                {"shape": "same", "kernel": "Fconv", "has_bias": False, "tflops": 4.0}]
        def performance(data):
            frame = pd.DataFrame(data)
            frame["duration_with_overhead_us"] = 60 / frame["tflops"]
            grouped = namespace["grouped_throughput"](frame)
            return namespace["shape_performance"](grouped, "FP32", {"same": 10.0})
        mismatched = performance(rows)
        self.assertEqual(len(mismatched), 2)
        self.assertTrue(mismatched["speedup"].isna().all())
        self.assertTrue(mismatched.loc[mismatched["has_bias"], "fconv_time_us"].isna().all())
        rows += [{"shape": "same", "kernel": "Fconv", "has_bias": True, "tflops": 6.0},
                 {"shape": "same", "kernel": "Conv3DV2", "has_bias": False, "tflops": 1.0}]
        paired = performance(rows).set_index("has_bias")
        self.assertEqual(paired.loc[True, "speedup"], 3.0)
        self.assertEqual(paired.loc[False, "speedup"], 4.0)
        self.assertEqual(paired.loc[True, "conv3d_ops_nn_time_us"], 30.0)
        self.assertEqual(paired.loc[True, "fconv_time_us"], 10.0)
        self.assertEqual(paired.loc[False, "conv3d_ops_nn_time_us"], 60.0)
        self.assertEqual(paired.loc[False, "fconv_time_us"], 15.0)


if __name__ == '__main__':
    unittest.main()
