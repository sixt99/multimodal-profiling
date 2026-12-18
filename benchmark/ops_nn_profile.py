"""Summarize five standalone ops-nn calls from msprof operator summaries."""

import csv
from decimal import Decimal, InvalidOperation
import re

from analysis.layout_overhead import (
    conv3d_ops_nn_layout_assignments,
    convolution_layout_stage,
    convolution_trace_shape,
)

STAGES = ("input_pack", "weight_pack", "convolution", "output_unpack", "other_device")
METRICS = ("device_span", *STAGES)
COLUMNS = tuple(f"conv3d_ops_nn_profiler_{metric}_time_us" for metric in METRICS)
WARMUPS = 2
SAMPLES = 3
DTYPES = {
    "FP32": {"FLOAT", "DT_FLOAT", "FLOAT32", "DT_FLOAT32", "FP32"},
    "BF16": {"BF16", "DT_BF16", "BFLOAT16", "DT_BFLOAT16"},
    "FP16": {"FP16", "DT_FP16", "FLOAT16", "DT_FLOAT16", "HALF", "DT_HALF"},
}
REQUIRED = {"Device_id", "Stream ID", "Task ID", "Op Name", "OP Type",
            "Input Shapes", "Output Shapes", "Input Formats", "Output Formats",
            "Input Data Types", "Output Data Types", "Task Start Time(us)", "Task Duration(us)"}
TASK_SIGNATURE_FIELDS = ("Op Name", "OP Type", "Input Shapes", "Output Shapes",
                         "Input Formats", "Output Formats", "Input Data Types", "Output Data Types")


def timestamp(value):
    try:
        number = Decimal(value.strip())
    except (AttributeError, InvalidOperation) as error:
        raise ValueError(f"invalid msprof timestamp or duration: {value!r}") from error
    if not number.is_finite() or number < 0:
        raise ValueError(f"invalid msprof timestamp or duration: {value!r}")
    return number


def task_order(key):
    start, device, stream, task_id = key
    # At equal timestamps, numeric task IDs preserve launch order on a
    # stream. Lexicographic ordering would put task 10 before task 9.
    task_order_id = (0, int(task_id)) if task_id.isdecimal() else (1, task_id)
    return start, device, stream, task_order_id


def read_tasks(directory):
    files = sorted(directory.rglob("mindstudio_profiler_output/op_summary_*.csv"))
    if not files:
        raise ValueError("msprof did not export op_summary_*.csv")
    tasks = {}
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not REQUIRED.issubset(reader.fieldnames or ()):
                raise ValueError(f"unsupported operator summary schema in {path.name}")
            for row in reader:
                if None in row or any(row[field] is None for field in REQUIRED):
                    raise ValueError(f"malformed operator summary row {reader.line_num} in {path.name}")
                start = timestamp(row["Task Start Time(us)"])
                key = (start, row["Device_id"], row["Stream ID"], row["Task ID"])
                if tasks.setdefault(key, row) != row:
                    raise ValueError(f"conflicting msprof records for task {key}")
    return [tasks[key] for key in sorted(tasks, key=task_order)]


def repeated_calls(tasks):
    """Partition a complete capture into repeated operator sequences."""
    count = WARMUPS + SAMPLES
    size, remainder = divmod(len(tasks), count)
    if not size or remainder or len({task["Device_id"] for task in tasks}) != 1:
        raise ValueError("expected five complete repeating ops-nn task sequences on one device")
    signature = [tuple(task[field] for field in TASK_SIGNATURE_FIELDS) for task in tasks[:size]]
    for offset in range(0, len(tasks), size):
        rows = tasks[offset:offset + size]
        if [tuple(task[field] for field in TASK_SIGNATURE_FIELDS) for task in rows] != signature:
            raise ValueError(f"ops-nn task sequence differs in call {offset // size + 1}")
        yield rows


def summarize_ops_nn_profile(directory, dtype, shapes, bias):
    totals = dict.fromkeys(METRICS, Decimal(0))
    details = []
    previous_end = Decimal(0)
    for call, rows in enumerate(repeated_calls(read_tasks(directory))):
        positions = [index for index, row in enumerate(rows) if row["OP Type"].casefold() == "conv3dv2"]
        if len(positions) != 1:
            raise ValueError(f"expected exactly one Conv3DV2 in ops-nn call {call + 1}")
        position = positions[0]
        # Match layout conversions independently of other tasks in this call.
        chain = [index for index, row in enumerate(rows)
                 if index == position or "transdata" in row["Op Name"].casefold()
                 or row["OP Type"].casefold() == "cast"]
        anchor = chain.index(position)
        assignments, ambiguous = conv3d_ops_nn_layout_assignments([rows[index] for index in chain], [anchor])
        if ambiguous:
            raise ValueError(f"ambiguous ops-nn task attribution in call {call + 1}")
        conversions = {chain[index] for index in assignments[anchor]}
        row = rows[position]
        actual_shape, actual_bias = convolution_trace_shape(rows, position, conversions)
        actual_shapes = tuple(tuple(map(int, dims.split(","))) for dims in re.findall(r"\(([^()]*)\)", actual_shape))
        if (actual_shapes != shapes or actual_bias != bias
                or any(row[field].split(";")[0].strip().upper() not in DTYPES[dtype]
                       for field in ("Input Data Types", "Output Data Types"))):
            raise ValueError(f"profiled ops-nn call {call + 1} has unexpected shape, bias, or dtype")
        stages = {index: convolution_layout_stage(rows[index]) for index in conversions}
        stages[position] = "convolution"

        start = timestamp(rows[0]["Task Start Time(us)"])
        end = start
        if start < previous_end:
            raise ValueError("overlapping ops-nn calls")
        timed = call >= WARMUPS
        for index, task in enumerate(rows):
            stage = stages.get(index, "other")
            if stage == "other":
                stage = "other_device"
            task_start = timestamp(task["Task Start Time(us)"])
            duration = timestamp(task["Task Duration(us)"])
            end = max(end, task_start + duration)
            if timed:
                totals[stage] += duration
            details.append({"call": call + 1, "timed": timed, "iteration": call - WARMUPS + 1 if timed else "",
                            "stage": stage, **task})
        if end <= start:
            raise ValueError("zero ops-nn device span")
        previous_end = end
        if timed:
            totals["device_span"] += end - start

    with (directory / "device_tasks.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = list(dict.fromkeys(column for task in details for column in task))
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(details)
    return dict(zip(COLUMNS, (float(totals[metric] / SAMPLES) for metric in METRICS)))
