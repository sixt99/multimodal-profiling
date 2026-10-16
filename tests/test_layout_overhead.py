import csv
import tempfile
import unittest
from pathlib import Path

from analysis.layout_overhead import native_layout_assignments
from analysis.analyse_end2end import analyze_trace


def row(kind, inputs, outputs, inf='NCDHW', outf='NCDHW', duration=1):
    return {'Op Name': 'aclnnConvolution_' + kind, 'OP Type': kind,
            'Input Shapes': inputs, 'Output Shapes': outputs,
            'Input Formats': inf, 'Output Formats': outf,
            'Input Data Types': ';'.join(['FLOAT'] * len(inputs.split(';'))),
            'Output Data Types': 'FLOAT', 'Device_id': '6', 'Stream ID': '2',
            'Task Duration(us)': duration}


class LayoutTests(unittest.TestCase):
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
        # Boundary conversion has two plausible owners: exclude both convolutions
        # from shape statistics while preserving run totals.
        self.assertEqual(native_layout_assignments(rows, [2, 4]), ({2: {1}, 4: set()}, {2, 4}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.csv'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            stats, shapes = analyze_trace(path)
            self.assertAlmostEqual(stats['native_conv_ms'], (50.76 + 33.84 + 36.96) / 1000)
            self.assertEqual(dict(shapes['Conv3DV2']), {})
            self.assertAlmostEqual(stats['total_ms'], sum(r['Task Duration(us)'] for r in rows) / 1000)

    def test_input_and_output_conversions(self):
        rows = [row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1'),
                row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1', '1,32,1,32,12', 'NCDHW;NCDHW'),
                row('TransData', '1,32,1,32,12', '1,1,4,32,12,8', 'NCDHW', 'NDC1HWC0:1')]
        self.assertEqual(native_layout_assignments(rows, [1]), ({1: {0, 2}}, set()))
        for key, value in [('Stream ID', '3'), ('Device_id', '0'), ('Output Formats', 'ND'),
                           ('Output Data Types', 'FLOAT16'), ('Output Shapes', '1,16,1,32,12')]:
            with self.subTest(key=key):
                changed = [dict(r) for r in rows]
                changed[0][key] = value
                self.assertEqual(native_layout_assignments(changed, [1]), ({1: {2}}, set()))

    def test_identical_shape_convolution_barrier(self):
        conversion = row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1')
        conv = row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1', '1,32,1,32,12', 'NCDHW;NCDHW')
        self.assertEqual(native_layout_assignments([conversion, conv, conv], [1, 2]), ({1: {0}, 2: set()}, set()))

    def test_missing_metadata_is_not_evidence(self):
        rows = [row('TransData', '1,1,4,32,12,8', '1,32,1,32,12', 'NDC1HWC0:1'),
                row('Conv3DV2', '1,32,1,32,12;32,32,1,1,1', '1,32,1,32,12', 'NCDHW;NCDHW')]
        del rows[0]['Output Formats']
        self.assertEqual(native_layout_assignments(rows, [1]), ({1: set()}, set()))


if __name__ == '__main__':
    unittest.main()
