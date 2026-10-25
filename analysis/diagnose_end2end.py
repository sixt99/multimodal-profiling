#!/usr/bin/env python3
"""Explain operation-time regressions using the existing comparison and raw CSVs.

No third-party dependencies. Does not rerun inference or modify experiments.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from analysis.analyse_end2end import _analyze_trace, convolution_durations, find_column
from analysis.layout_overhead import conv3d_ops_nn_layout_assignments
from analysis.trace_shapes import canonical_convolution_shape, convolution_has_bias


def accounting(before_total, after_total, before_conv, after_conv):
    saved = before_conv - after_conv
    residual = (after_total - after_conv) - (before_total - before_conv)
    return {
        'before_total_ms': before_total, 'after_total_ms': after_total,
        'before_matched_conv_ms': before_conv, 'after_matched_conv_ms': after_conv,
        'conv_saved_ms': saved, 'outside_matched_conv_delta_ms': residual,
        'total_delta_ms': after_total - before_total,
        'operation_sum_speedup': before_total / after_total if after_total else None,
        'expected_total_if_remainder_unchanged_ms': before_total - saved,
    }


def report_pairs(path):
    text = path.read_text()
    pattern = re.compile(r'Matched pair (\d+): conv3d_ops_nn: (\S+) Fconv: (\S+)')
    matches = list(pattern.finditer(text))
    pairs = []
    for i, match in enumerate(matches):
        block = text[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        conv = re.search(r'Matched convolution time: conv3d_ops_nn=([\d.eE+-]+) ms, Fconv=([\d.eE+-]+)', block)
        total = re.search(r'Total operation time: conv3d_ops_nn=([\d.eE+-]+) ms, Fconv=([\d.eE+-]+)', block)
        if not conv or not total:
            raise ValueError(f'Incomplete report for pair {match[1]}')
        pairs.append({'pair': match[1], 'before': match[2], 'after': match[3],
                      'label': block.strip().splitlines()[0],
                      **accounting(*map(float, total.groups()), *map(float, conv.groups()))})
    if not pairs:
        raise ValueError('No matched-pair records found in report')
    return pairs


def csv_pairs(path, experiments_dir):
    pairs = []
    with path.open(newline='', encoding='utf-8-sig') as handle:
        for i, row in enumerate(csv.DictReader(handle), 1):
            pairs.append({'pair': str(i), 'label': row.get('model', ''),
                          'before': str(experiments_dir / row['run']),
                          'after': str(experiments_dir / row['fconv_run']),
                          **accounting(float(row['total_ms']), float(row['fconv_total_ms']),
                                       float(row['conv_ms']), float(row['fconv_conv_ms']))})
    return pairs


def relocate(value, repo):
    """Allow a report recorded under /workspace to be read in another checkout."""
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()
    for i, part in enumerate(path.parts):
        if part.startswith('experiments_') or part == 'experiments':
            return repo.joinpath(*path.parts[i:]).resolve()
    return path.resolve()


def traces(run):
    paths = sorted({p for prof in run.glob('PROF_*') if prof.is_dir()
                    for p in prof.rglob('op_summary*.csv') if p.is_file()})
    if not paths:
        raise ValueError(f'No PROF_*/**/op_summary*.csv in {run}')
    return paths


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        duration = find_column(fields, ('Task Duration(us)', 'Duration(us)'), path)
        name = find_column(fields, ('Op Name', 'Name'), path)
        kind = find_column(fields, ('OP Type', 'Type'), path)
        return list(reader), duration, name, kind


def kernel(row, name, kind):
    values = {str(row.get(c, '')).strip().casefold() for c in (name, kind)}
    return next((k for k in ('conv3dv2', 'fconv') if k in values), None)


def interval_summary(intervals):
    """Union tasks across streams of one device, within one CSV's clock domain."""
    if not intervals:
        return None
    ordered = sorted(intervals)
    left, right = ordered[0]
    busy = 0.0
    for start, end in ordered[1:]:
        if start > right:
            busy += right - left
            left, right = start, end
        else:
            right = max(right, end)
    busy += right - left
    span = max(end for _, end in ordered) - ordered[0][0]
    summed = sum(end - start for start, end in ordered)
    return {'span_ms': span / 1000, 'busy_union_ms': busy / 1000,
            'uncovered_ms': max(0, span - busy) / 1000,
            'summed_ms': summed / 1000, 'overlap_ms': max(0, summed - busy) / 1000}


def task_key(row, role, name, kind):
    # Preserve shapes, dtypes and layouts: a global operator mean can conceal
    # different work. Device/stream IDs remain in a separate inventory.
    return (role, str(row.get(kind, '')), str(row.get(name, '')),
            str(row.get('Input Shapes', '')), str(row.get('Output Shapes', '')),
            str(row.get('Input Data Types', row.get('Input Dtypes', row.get('Input DTypes', '')))),
            str(row.get('Output Data Types', row.get('Output Dtypes', row.get('Output DTypes', '')))),
            str(row.get('Input Formats', '')), str(row.get('Output Formats', '')))


def inventory(paths, expected_kernel, eligible):
    groups = defaultdict(list)
    lanes = defaultdict(lambda: {'calls': 0, 'total_ms': 0.0})
    timelines, fingerprints, warnings = [], defaultdict(list), []
    for path in paths:
        rows, duration, name, kind = read_rows(path)
        positions = [i for i, r in enumerate(rows) if kernel(r, name, kind) == 'conv3dv2']
        layouts, ambiguous = conv3d_ops_nn_layout_assignments(rows, positions, name, kind)
        matched = set()
        for i, row in enumerate(rows):
            if kernel(row, name, kind) != expected_kernel or i in ambiguous:
                continue
            try:
                shape = (canonical_convolution_shape(row.get('Input Shapes'), row.get('Output Shapes')),
                         convolution_has_bias(row.get('Input Shapes'), row.get('Output Shapes')))
            except ValueError:
                continue
            if shape in eligible:
                matched.add(i)
                if expected_kernel == 'conv3dv2':
                    matched.update(layouts[i])
        times = defaultdict(list)
        start_column = next((c for c in ('Task Start Time(us)', 'Start Time(us)')
                             if rows and c in rows[0]), None)
        invalid_durations = 0
        for i, row in enumerate(rows):
            try:
                us = float(row.get(duration) or 0)
                if not math.isfinite(us) or us < 0:
                    raise ValueError()
            except ValueError:
                invalid_durations += 1
                us = 0.0
            role = 'matched_convolution' if i in matched else 'outside_matched_convolution'
            groups[task_key(row, role, name, kind)].append(us / 1000)
            device = next((str(row[c]) for c in ('Device_id', 'Device ID', 'Device Id') if c in row), '?')
            stream = next((str(row[c]) for c in ('Stream ID', 'Stream Id', 'Stream_id') if c in row), '?')
            lane = lanes[f'{path}: device={device}, stream={stream}']
            lane['calls'] += 1
            lane['total_ms'] += us / 1000
            if start_column:
                try:
                    start = float(row[start_column])
                    if math.isfinite(start):
                        times[device].append((start, start + us))
                except (ValueError, TypeError):
                    pass
        for device, intervals in times.items():
            timelines.append({'trace': str(path), 'device': device,
                              'timestamped_tasks': len(intervals), **interval_summary(intervals)})
        if invalid_durations:
            warnings.append(f'{path}: {invalid_durations} invalid durations treated as zero')
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        fingerprints[digest.hexdigest()].append(str(path))
    duplicates = [p for p in fingerprints.values() if len(p) > 1]
    if duplicates:
        warnings.append('Identical CSV contents found; check for duplicated exports. They are counted to reproduce analyse_end2end.')
    return groups, {'traces': list(map(str, paths)), 'lanes': dict(lanes),
                    'timelines': timelines, 'identical_csv_files': duplicates, 'warnings': warnings}


def statistics(values):
    ordered = sorted(values)
    n = len(ordered)
    return {'calls': n, 'total_ms': sum(ordered),
            'mean_ms': sum(ordered) / n if n else 0.0,
            'p50_ms': ordered[(n - 1) // 2] if n else 0.0,
            'p95_ms': ordered[math.ceil(.95 * n) - 1] if n else 0.0}


def group_changes(before, after):
    result = []
    for key in sorted(before.keys() | after.keys()):
        b, a = statistics(before.get(key, [])), statistics(after.get(key, []))
        common = min(b['calls'], a['calls'])
        result.append({**dict(zip(('role', 'op_type', 'op_name', 'input_shapes', 'output_shapes',
                                  'input_dtypes', 'output_dtypes', 'input_formats', 'output_formats'), key)),
                       **{f'before_{k}': v for k, v in b.items()},
                       **{f'after_{k}': v for k, v in a.items()},
                       'delta_ms': a['total_ms'] - b['total_ms'],
                       'call_count_effect_ms': (a['calls'] - common) * a['mean_ms'] - (b['calls'] - common) * b['mean_ms'],
                       'mean_duration_effect_ms': common * (a['mean_ms'] - b['mean_ms'])})
    return sorted(result, key=lambda r: -r['delta_ms'])


def metadata_changes(before, after):
    manifests = []
    for run in (before, after):
        path = run / 'run.json'
        manifests.append(json.loads(path.read_text()) if path.is_file() else {})
    changes = []
    for section in ('parameters', 'hardware', 'fconv'):
        b, a = (m.get(section) or {} for m in manifests)
        if not isinstance(b, dict) or not isinstance(a, dict):
            continue
        for key in sorted(b.keys() | a.keys()):
            if key in {'FCONV_ENABLE', 'FCONV_GIT_COMMIT'}:
                continue
            if b.get(key) != a.get(key):
                changes.append({'field': f'{section}.{key}', 'before': b.get(key), 'after': a.get(key)})
    return changes


def diagnose(before, after):
    bp, ap = traces(before), traces(after)
    bd, ad = convolution_durations(bp), convolution_durations(ap)
    eligible = bd['Conv3DV2'].keys() & ad['Fconv'].keys()
    if not eligible:
        raise ValueError('No matching Conv3DV2/Fconv shapes and bias settings')
    bg, bi = inventory(bp, 'conv3dv2', eligible)
    ag, ai = inventory(ap, 'fconv', eligible)
    total = lambda groups, role=None: sum(sum(v) for k, v in groups.items() if role is None or k[0] == role)
    result = accounting(total(bg), total(ag), total(bg, 'matched_convolution'), total(ag, 'matched_convolution'))
    # Match the original report's inclusion rules, including baseline layout.
    assert math.isclose(result['before_matched_conv_ms'], sum(bd['Conv3DV2'][k] for k in eligible), abs_tol=1e-6)
    assert math.isclose(result['after_matched_conv_ms'], sum(ad['Fconv'][k] for k in eligible), abs_tol=1e-6)
    changes = group_changes(bg, ag)
    assert math.isclose(sum(r['delta_ms'] for r in changes), result['total_delta_ms'], abs_tol=1e-6)
    bc, ac = Counter(), Counter()
    for path in bp:
        bc.update(_analyze_trace(path)[2]['Conv3DV2'])
    for path in ap:
        ac.update(_analyze_trace(path)[2]['Fconv'])
    calls = [{'shape': k[0], 'bias': k[1], 'before_calls': bc[k], 'after_calls': ac[k]}
             for k in sorted(eligible)]
    return {'accounting': result, 'before': bi, 'after': ai, 'eligible_shape_count': len(eligible),
            'convolution_calls': calls, 'metadata_changes': metadata_changes(before, after), 'groups': changes}


def type_changes(groups):
    totals = {}
    for group in groups:
        key = group['role'], group['op_type']
        row = totals.setdefault(key, {'role': key[0], 'op_type': key[1],
                                     'before_calls': 0, 'after_calls': 0,
                                     'before_total_ms': 0.0, 'after_total_ms': 0.0, 'delta_ms': 0.0})
        for field in ('before_calls', 'after_calls', 'before_total_ms', 'after_total_ms', 'delta_ms'):
            row[field] += group[field]
    return sorted(totals.values(), key=lambda r: -r['delta_ms'])


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--comparison-csv', type=Path)
    source.add_argument('--report', type=Path, help='Saved stdout from analyse_end2end.py')
    source.add_argument('--before', type=Path, help='One baseline run directory')
    parser.add_argument('--after', type=Path, help='Fconv directory corresponding to --before')
    parser.add_argument('--experiments-dir', type=Path, help='Resolve comparison CSV relative paths against this directory')
    parser.add_argument('--repo-dir', type=Path, default=REPO, help='Root for relocated experiment paths')
    parser.add_argument('--output-dir', type=Path, default=REPO / 'results_diagnostics')
    parser.add_argument('--top', type=int, default=5, help='Number of worst regressing pairs to inspect')
    parser.add_argument('--top-ops', type=int, default=12)
    parser.add_argument('--summary-only', action='store_true', help='Use saved numbers without raw experiment files')
    args = parser.parse_args(argv)
    if bool(args.before) != bool(args.after):
        parser.error('--before and --after must be supplied together')
    if args.top < 1 or args.top_ops < 1:
        parser.error('--top and --top-ops must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.report:
        pairs = report_pairs(args.report)
    elif args.comparison_csv:
        experiments = args.experiments_dir
        if experiments is None:
            name = args.comparison_csv.parent.name
            if not name.startswith('results_'):
                parser.error('Use --experiments-dir when the CSV is outside results_<label>')
            experiments = args.repo_dir / name.replace('results_', 'experiments_', 1)
        pairs = csv_pairs(args.comparison_csv, experiments)
    else:
        pairs = [{'pair': '1', 'label': 'Explicit run pair',
                  'before': str(args.before), 'after': str(args.after)}]
    known = [p for p in pairs if 'total_delta_ms' in p]
    regressions = [p for p in known if p['conv_saved_ms'] > 0 and p['total_delta_ms'] > 0]
    selected = sorted(regressions, key=lambda p: -p['total_delta_ms'])[:args.top] if known else pairs
    print('Metric: SUM of recorded operation durations, NOT wall-clock inference time.')
    print('Residual includes everything outside matched convolutions, including unassigned conversions and unmatched convolutions.')
    print(f'{len(pairs)} pairs; {len(regressions)} have faster matched convolutions but slower operation sums.')
    write_csv(args.output_dir / 'pair_accounting.csv', known)
    failures = 0
    for p in selected:
        print(f"\nPair {p['pair']}: {p['label']}")
        if 'total_delta_ms' in p:
            print(f"  Convolution saved {p['conv_saved_ms']/1000:.3f} s; remainder grew "
                  f"{p['outside_matched_conv_delta_ms']/1000:.3f} s; net increase {p['total_delta_ms']/1000:.3f} s.")
        if args.summary_only:
            continue
        before, after = (relocate(p[k], args.repo_dir) for k in ('before', 'after'))
        try:
            detail = diagnose(before, after)
        except (OSError, ValueError) as error:
            failures += 1
            print(f'  Cannot inspect raw traces: {error}', file=sys.stderr)
            continue
        stem = args.output_dir / f"pair_{p['pair']}"
        write_csv(stem.with_suffix('.csv'), detail['groups'])
        types = type_changes(detail['groups'])
        write_csv(args.output_dir / f"pair_{p['pair']}_types.csv", types)
        detail['runs'] = {'before': str(before), 'after': str(after)}
        stem.with_suffix('.json').write_text(json.dumps(detail, indent=2) + '\n')
        if 'total_delta_ms' in p:
            for key in ('before_total_ms', 'after_total_ms', 'before_matched_conv_ms', 'after_matched_conv_ms'):
                if not math.isclose(p[key], detail['accounting'][key], rel_tol=1e-8, abs_tol=.01):
                    print(f'  WARNING: saved {key} differs from raw CSVs; check for stale reports/changed exports.')
        else:
            print('  Accounting (milliseconds):', json.dumps(detail['accounting']))
        for change in detail['metadata_changes']:
            print(f"  Metadata differs: {change['field']}: {str(change['before'])[:100]} -> {str(change['after'])[:100]}")
        for row in detail['convolution_calls']:
            if row['before_calls'] != row['after_calls']:
                print(f"  WARNING: matched convolution calls differ: {row['before_calls']}->{row['after_calls']} | {row['shape']} | bias={row['bias']}")
        for side in ('before', 'after'):
            for warning in detail[side]['warnings']:
                print(f'  {side}: {warning}')
            if not detail[side]['timelines']:
                print(f'  {side}: no usable task start times; overlap/span cannot be measured.')
        print('  Largest operator-TYPE increases outside matched convolution:')
        for row in [r for r in types if r['role'] != 'matched_convolution' and r['delta_ms'] > 0][:args.top_ops]:
            print(f"    +{row['delta_ms']/1000:.3f} s | {row['op_type']} | {row['before_calls']}->{row['after_calls']} calls")
        print('  Largest operator/SHAPE increases (delta, calls before->after, mean ms before->after):')
        increases = [r for r in detail['groups'] if r['role'] != 'matched_convolution' and r['delta_ms'] > 0]
        for row in increases[:args.top_ops]:
            print(f"    +{row['delta_ms']/1000:.3f} s | {row['before_calls']}->{row['after_calls']} calls | "
                  f"{row['before_mean_ms']:.4f}->{row['after_mean_ms']:.4f} ms | "
                  f"{row['op_type']} / {row['op_name']} | {row['input_shapes'][:100]}")
        for side in ('before', 'after'):
            for timeline in detail[side]['timelines'][:4]:
                print(f"  {side} device={timeline['device']}: task span={timeline['span_ms']/1000:.3f} s, "
                      f"busy union={timeline['busy_union_ms']/1000:.3f} s, uncovered={timeline['uncovered_ms']/1000:.3f} s. "
                      'Profiler task envelope only, not full inference latency.')
        print(f'  Full operator deltas: {stem.with_suffix(".csv")}')
        print(f'  Timelines, streams and metadata: {stem.with_suffix(".json")}')
    print(f'\nSaved accounting for all pairs: {args.output_dir / "pair_accounting.csv"}')
    print('Operator count/mean decompositions identify where time changed; they do not prove its cause.')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
