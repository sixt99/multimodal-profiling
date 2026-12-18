#!/usr/bin/env python3
"""Aggregate separate Conv3DV2 layout tasks from saved ops-nn profiler CSVs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from math import isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.layout_overhead import (
    conv3d_ops_nn_layout_assignments,
    convolution_layout_stage,
    convolution_trace_shape,
)
from analysis.trace_shapes import in_trace_comparison_scope

STAGES = ("input_pack", "weight_pack", "convolution", "output_unpack", "other")
DTYPES = {"FLOAT": "FP32", "DT_FLOAT": "FP32", "DT_FLOAT32": "FP32", "FP32": "FP32",
          "DT_BF16": "BF16", "BF16": "BF16", "DT_FLOAT16": "FP16", "FP16": "FP16"}
LANE_FIELDS = ("Device_id", "Model ID", "Task ID", "Stream ID")
REQUIRED_FIELDS = (*LANE_FIELDS, "Op Name", "OP Type", "Input Shapes", "Output Shapes",
                   "Input Formats", "Output Formats", "Input Data Types", "Output Data Types",
                   "Task Duration(us)")


def read_trace(path):
    # Keep one barrier per run of unrelated tasks on a stream. The existing
    # attribution logic must never match conversions across such a barrier.
    rows, positions = [], []
    barriers = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader([handle.readline()]))
        if tuple(header[:4]) != LANE_FIELDS or not set(REQUIRED_FIELDS).issubset(header):
            raise ValueError(f"{path}: unsupported operator summary schema")
        for line in handle:
            if "aclnnConvolution_" not in line and "Conv3DV2" not in line:
                device, _, _, stream, _ = line.split(",", 4)
                key = (device, stream)
                if key not in barriers:
                    rows.append({"Device_id": device, "Stream ID": stream})
                    barriers.add(key)
                continue
            row = dict(zip(header, next(csv.reader([line]))))
            barriers.discard((row["Device_id"], row["Stream ID"]))
            if row["OP Type"].casefold() == "conv3dv2":
                positions.append(len(rows))
            rows.append(row)
    return rows, positions


def trace_timings(path, counts):
    rows, positions = read_trace(path)
    assignments, ambiguous = conv3d_ops_nn_layout_assignments(rows, positions)
    for position in positions:
        if position in ambiguous:
            counts["ambiguous"] += 1
            continue
        row = rows[position]
        dtype = DTYPES.get(row["Input Data Types"].split(";")[0].strip().upper())
        if dtype is None or dtype != DTYPES.get(row["Output Data Types"].split(";")[0].strip().upper()):
            counts["unsupported_dtype"] += 1
            continue
        conversions = assignments[position]
        tasks = [(convolution_layout_stage(rows[index]), rows[index]) for index in conversions]
        formats = row["Input Formats"].split(";")
        if formats[0] == "NCDHW" and formats[1:2] == ["NCDHW"] and row["Output Formats"] == "NCDHW":
            layout = "direct"
        elif formats[0].startswith("NDC1HWC0") and formats[1:2] and formats[1].startswith("FRACTAL_Z_3D"):
            layout = "blocked"
            if not {"input_pack", "weight_pack", "output_unpack"}.issubset(stage for stage, _ in tasks):
                counts["incomplete_blocked"] += 1
                continue
        else:
            counts["unsupported_layout"] += 1
            continue

        try:
            shape, bias = convolution_trace_shape(rows, position, conversions)
            if not in_trace_comparison_scope(shape, row):
                counts["outside_comparison_scope"] += 1
                continue
            timing = dict.fromkeys(STAGES, 0.0)
            for stage, task in [("convolution", row), *tasks]:
                duration = float(task["Task Duration(us)"])
                if not isfinite(duration) or duration < 0:
                    raise ValueError("invalid task duration")
                timing[stage] += duration
        except (ValueError, IndexError):
            counts["invalid_shape_or_duration"] += 1
            continue

        counts[layout] += 1
        yield (dtype, shape, bias), timing


def summarize_trace(path):
    totals = defaultdict(Counter)
    counts = Counter()
    for key, timing in trace_timings(path, counts):
        totals[key].update(timing)
        totals[key]["samples"] += 1
    return totals, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="op_summary CSVs or directories of saved runs")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV with mean device task durations")
    parser.add_argument("--jobs", type=int, default=1, help="Number of trace files to analyze in parallel")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    paths = sorted({file.resolve() for path in args.inputs
                    for file in (path.rglob("op_summary*.csv") if path.is_dir() else [path])})
    if not paths:
        parser.error("no operator summary CSVs found")
    totals = defaultdict(Counter)
    counts = Counter()
    executor = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else nullcontext()
    try:
        with executor as pool:
            summaries = (pool.map if pool else map)(summarize_trace, paths)
            for index, (trace_totals, trace_counts) in enumerate(summaries, 1):
                counts.update(trace_counts)
                for key, timing in trace_totals.items():
                    totals[key].update(timing)
                if index % 20 == 0 or index == len(paths):
                    print(f"Processed {index}/{len(paths)} traces", flush=True)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    if not totals:
        parser.error("no complete ops-nn samples found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dtype", "shape", "has_bias", "samples",
                         *(f"ops_nn_trace_{stage}_time_us" for stage in STAGES)))
        for (dtype, shape, bias), values in sorted(totals.items()):
            writer.writerow((dtype, shape, bias, values["samples"],
                             *(values[stage] / values["samples"] for stage in STAGES)))
    temporary.replace(args.output)
    print(f"Wrote {len(totals)} shape rows to {args.output}")
    print("Sample counts:", ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))


if __name__ == "__main__":
    main()
