import csv
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from analysis import diagnose_end2end as diag


class DiagnoseEnd2EndTests(unittest.TestCase):
    def test_report_accounting_explains_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.txt'
            path.write_text('''Matched pair 102: conv3d_ops_nn: /runs/before Fconv: /runs/after
  model | 480x832 | 50 steps | 81 frames
  Matched convolution time: conv3d_ops_nn=10.0 ms, Fconv=2.0 ms, speedup=5x
  Total operation time: conv3d_ops_nn=100.0 ms, Fconv=120.0 ms, speedup=0.833x
''')
            pair, = diag.report_pairs(path)
            self.assertEqual(pair['conv_saved_ms'], 8)
            self.assertEqual(pair['outside_matched_conv_delta_ms'], 28)
            self.assertEqual(pair['total_delta_ms'], 20)
            self.assertEqual(pair['expected_total_if_remainder_unchanged_ms'], 92)

    def test_timeline_union_counts_overlapping_streams_once(self):
        result = diag.interval_summary([(0, 1000), (500, 1500), (2000, 3000)])
        self.assertEqual(result, {'span_ms': 3, 'busy_union_ms': 2.5,
                                  'uncovered_ms': .5, 'summed_ms': 3, 'overlap_ms': .5})

    def test_count_and_mean_decomposition_reconciles_added_removed_and_changed_work(self):
        base = ('outside_matched_convolution', 'MatMul', 'MatMul', '1', '1', '', '', '', '')
        added, removed = tuple(['new'] + list(base[1:])), tuple(['gone'] + list(base[1:]))
        changes = diag.group_changes({base: [1, 1], removed: [5]}, {base: [2, 2, 2], added: [7]})
        self.assertEqual(sum(r['delta_ms'] for r in changes), 6)
        for row in changes:
            self.assertEqual(row['delta_ms'], row['call_count_effect_ms'] + row['mean_duration_effect_ms'])
        row = next(r for r in changes if r['role'] == base[0])
        self.assertEqual(row['call_count_effect_ms'], 2)
        self.assertEqual(row['mean_duration_effect_ms'], 2)

    def test_raw_diagnosis_reconciles_residual_and_exposes_allocator_and_duplicate_exports(self):
        fields = ['Op Name', 'OP Type', 'Input Shapes', 'Output Shapes',
                  'Task Duration(us)', 'Task Start Time(us)', 'Device_id', 'Stream ID']
        def task(name, duration, start, stream='1'):
            return dict(zip(fields, [name, name, '1,32,1,1,16;32,32,1,1,1',
                                     '1,32,1,1,16', duration, start, '0', stream]))
        with tempfile.TemporaryDirectory() as tmp:
            before, after = Path(tmp) / 'before', Path(tmp) / 'after'
            for run, rows, conf in (
                (before, [task('Conv3DV2', 10000, 0), task('MatMul', 10000, 5000)], {}),
                (after, [task('Fconv', 2000, 0), task('MatMul', 30000, 1000, '2')],
                 {'PYTORCH_NPU_ALLOC_CONF': 'expandable_segments:True'}),
            ):
                prof = run / 'PROF_test'
                prof.mkdir(parents=True)
                with (prof / 'op_summary_test.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                (run / 'run.json').write_text(json.dumps({'fconv': conf}))
            result = diag.diagnose(before, after)
            self.assertEqual(result['accounting']['conv_saved_ms'], 8)
            self.assertEqual(result['accounting']['outside_matched_conv_delta_ms'], 20)
            self.assertEqual(result['accounting']['total_delta_ms'], 12)
            self.assertEqual(result['groups'][0]['op_type'], 'MatMul')
            self.assertEqual(result['groups'][0]['delta_ms'], 20)
            self.assertEqual(result['before']['timelines'][0]['overlap_ms'], 5)
            self.assertEqual(result['metadata_changes'][0]['field'], 'fconv.PYTORCH_NPU_ALLOC_CONF')
            output = Path(tmp) / 'diagnostics'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(diag.main(['--before', str(before), '--after', str(after),
                                            '--output-dir', str(output)]), 0)
            self.assertTrue((output / 'pair_1.csv').is_file())
            self.assertTrue((output / 'pair_1_types.csv').is_file())
            self.assertEqual(json.loads((output / 'pair_1.json').read_text())['accounting'], result['accounting'])
            original = before / 'PROF_test/op_summary_test.csv'
            duplicate = original.with_name('op_summary_duplicate.csv')
            duplicate.write_bytes(original.read_bytes())
            paths = diag.traces(before)
            eligible = {('ignored', False)}
            _, inventory = diag.inventory(paths, 'conv3dv2', eligible)
            self.assertEqual(len(inventory['identical_csv_files']), 1)
            self.assertTrue(inventory['warnings'])

    def test_matched_baseline_layout_is_removed_from_residual_exactly_once(self):
        shape = '1,32,1,1,16'
        blocked = '1,1,4,1,16,8'
        rows = [
            {'Op Name': 'aclnnConvolution_TransData', 'OP Type': 'TransData',
             'Input Shapes': blocked, 'Output Shapes': shape,
             'Input Formats': 'NDC1HWC0', 'Output Formats': 'NCDHW',
             'Input Data Types': 'FLOAT', 'Output Data Types': 'FLOAT', 'Task Duration(us)': 2000},
            {'Op Name': 'aclnnConvolution_Conv3DV2', 'OP Type': 'Conv3DV2',
             'Input Shapes': shape + ';32,32,1,1,1', 'Output Shapes': shape,
             'Input Formats': 'NCDHW;NCDHW', 'Output Formats': 'NCDHW',
             'Input Data Types': 'FLOAT;FLOAT', 'Output Data Types': 'FLOAT', 'Task Duration(us)': 10000},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'op_summary.csv'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            canonical = diag.canonical_convolution_shape(rows[1]['Input Shapes'], shape)
            groups, _ = diag.inventory([path], 'conv3dv2', {(canonical, False)})
            self.assertEqual(sum(sum(values) for values in groups.values()), 12)
            self.assertTrue(all(k[0] == 'matched_convolution' for k in groups))


if __name__ == '__main__':
    unittest.main()
