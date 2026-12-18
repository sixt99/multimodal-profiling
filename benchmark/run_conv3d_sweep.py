#!/usr/bin/env python3
"""Benchmark CSV shapes with the standalone convolution comparison harness."""

import argparse
import csv
import json
import importlib.util
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from contextlib import contextmanager
import fcntl
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.trace_shapes import check_measurement_source
from benchmark.ops_nn_profile import COLUMNS as OPS_NN_PROFILE_COLUMNS, summarize_ops_nn_profile


ERROR_COLUMNS = (
    "elements", "nonfinite_errors", "mean_abs_error", "variance_abs_error",
    "abs_error_lt_1e_3_percent", "abs_error_lt_1e_2_percent", "abs_error_lt_1e_1_percent",
)
BASE_COLUMNS = ("dtype", "shape", "has_bias", "arithmetic_intensity")
TIMESTAMP_COLUMN = "updated_at_utc"
PREPROCESS_COLUMNS = {
    "input": "fconv_preprocess_input_time_us",
    "weights": "fconv_preprocess_weights_time_us",
    "both": "fconv_preprocess_time_us",
}
COLUMNS = ("dtype", "shape", "has_bias", "arithmetic_intensity", "conv3d_ops_nn_tflops", "fconv_tflops", "speedup",
           "conv3d_ops_nn_time_us", "fconv_time_us", *PREPROCESS_COLUMNS.values(), *ERROR_COLUMNS, "error_code",
           "return_code", TIMESTAMP_COLUMN)
ADAPTER_STAGES = {
    "input packing": "input_pack_time_us",
    "weight packing": "weight_pack_time_us",
    "kernel": "convolution_time_us",
    "output unpacking": "output_unpack_time_us",
}
OPTIONAL_COLUMNS = {
    backend: (f"{backend}_tflops", f"{backend}_time_us", f"{backend}_speedup",
              *(f"{backend}_{name}" for name in ERROR_COLUMNS),
              *(f"{backend}_{name}" for name in ADAPTER_STAGES.values()))
    for backend in ("conv3d_catlass", "conv3d_ascendc")
}
TECHNIQUES = ("conv3d_ops_nn", "fconv", "conv3d_catlass", "conv3d_ascendc")
DTYPES = {"FP32": "FP32", "FLOAT": "FP32", "FLOAT32": "FP32",
          "BF16": "BF16", "BFLOAT16": "BF16", "FP16": "FP16", "FLOAT16": "FP16"}


def load_shape_check(source):
    """Load the bridge's pure shape rules from the benchmarked checkout."""
    source = Path(source).resolve()
    for root in (source, *source.parents):
        path = root / "conv/fconv/pytorch/fconv_npu/shape_support.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("fconv_shape_support", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.shape_unsupported_reason
    raise ValueError(f"Bridge shape rules not found under {source}; update the Fconv checkout "
                     "and pass --fconv-source PATH")


def parse_shape(value):
    # Accept both exported CSV shapes and canonical '(...) -> (...) -> (...)'.
    value = re.sub(r"\s*,\s*", ",", value.strip())
    parts = re.sub(r"[(){}]", "", value).replace("->", " ").split()
    if len(parts) != 3:
        raise ValueError("shape must contain input, weight and output dimensions")
    shapes = tuple(tuple(int(n) for n in part.split(",")) for part in parts)
    if any(len(shape) != 5 or any(n <= 0 for n in shape) for shape in shapes):
        raise ValueError("each tensor must have five positive dimensions")
    inputs, weights, outputs = shapes
    expected = (inputs[0], weights[0], *(inputs[i] - weights[i] + 1 for i in (2, 3, 4)))
    if inputs[1] != weights[1] or outputs != expected:
        raise ValueError("shapes must describe an unpadded, stride-1 convolution")
    return shapes


def parse_bias(value):
    """Read CSV booleans; legacy files without bias information default to true."""
    text = str(value).strip().lower() if value is not None else ""
    if text in ("true", "1", "yes", ""):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"invalid has_bias value: {value!r}")


def read_cases(inputs, dtype_override=None):
    cases = {}
    for source in inputs:
        files = sorted(source.glob("*.csv")) if source.is_dir() else [source]
        if not files:
            raise ValueError(f"No CSV files in {source}")
        for path in files:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if "shape" not in (reader.fieldnames or ()):
                    if source.is_dir():
                        print(f"Skipping {path}: no shape column")
                        continue
                    raise ValueError(f"{path}: missing shape column")
                for line, row in enumerate(reader, 2):
                    try:
                        shapes = parse_shape(row["shape"])
                        raw_dtype = dtype_override or row.get("dtype")
                        if not raw_dtype:
                            raw_dtype = path.stem.rsplit("_", 1)[-1].upper()
                            if raw_dtype not in DTYPES:
                                raw_dtype = "FP32"
                        dtype = DTYPES[str(raw_dtype).strip().upper()]
                        has_bias = parse_bias(row.get("has_bias"))
                    except (ValueError, KeyError, TypeError, AttributeError) as error:
                        raise ValueError(f"{path}:{line}: invalid shape, dtype or bias: {error}") from error
                    cases.setdefault((dtype, shapes, has_bias), None)
    if not cases:
        raise ValueError("No shapes found in the input CSVs")
    return list(cases)


def parse_error_stats(output, backend="Fconv"):
    match = re.search(
        r"(?:^|\n)[ \t]*(?:\*[ \t]+)?" + re.escape(backend) + r" error statistics: elements=(\d+), "
        r"nonfinite errors=(\d+), mean abs error=([^,\s]+), variance abs error=([^,\s]+), "
        r"abs error < 1e-3=([^,%\s]+)%, abs error < 1e-2=([^,%\s]+)%, "
        r"abs error < 1e-1=([^,%\s]+)%", output,
    )
    if not match:
        raise ValueError(f"missing {backend} error statistics")
    elements, nonfinite, mean, variance, below_1e_3, below_1e_2, below_1e_1 = match.groups()
    elements, nonfinite = int(elements), int(nonfinite)
    mean, variance = float(mean), float(variance)
    percentages = tuple(map(float, (below_1e_3, below_1e_2, below_1e_1)))
    if not 0 <= nonfinite <= elements or any(math.isnan(v) or v < 0 for v in (mean, variance)):
        raise ValueError(f"invalid {backend} error statistics")
    if nonfinite and not (math.isinf(mean) and math.isinf(variance)):
        raise ValueError(f"nonfinite {backend} errors require infinite statistics")
    if not nonfinite and not all(math.isfinite(v) for v in (mean, variance)):
        raise ValueError(f"invalid {backend} error statistics")
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in percentages):
        raise ValueError(f"invalid {backend} error percentages")
    if not percentages[0] <= percentages[1] <= percentages[2]:
        raise ValueError(f"non-monotonic {backend} error percentages")
    return dict(zip(ERROR_COLUMNS, (elements, nonfinite, mean, variance, *percentages)))


def parse_metrics(output, returncode):
    parse_error_stats(output)
    # Keep completed Fconv measurements if only the optional plugin could not execute.
    plugin_error = returncode == 500001 % 256 and any(
        f"{backend} execution error:" in output for backend in OPTIONAL_COLUMNS)
    if returncode and not plugin_error:
        raise ValueError(f"executable exited with code {returncode}")
    metrics = []
    for label in ("conv3d_ops_nn TFLOP/s", "Fconv TFLOP/s"):
        matches = re.findall(re.escape(label) + r":\s*([^\s]+)", output)
        if not matches:
            raise ValueError(f"missing {label}")
        value = float(matches[-1])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {label}: {value}")
        metrics.append(value)
    return *metrics, metrics[1] / metrics[0]


def parse_optional_metrics(output, fconv_time_us, backend):
    """Optional backend/Fconv ratios use measured call times."""
    if f"{backend} skipped:" in output or f"{backend} FP32 is not available" in output:
        return {}
    failure = re.search(re.escape(backend) + r" execution error:\s*(.+)", output)
    if failure:
        raise ValueError(failure.group(0))
    values = []
    for label, suffix, scale in ((f"{backend} TFLOP/s", "", 1), (f"{backend} time", r"\s+ms\b", 1000)):
        matches = re.findall(re.escape(label) + r":\s*([^\s]+)" + suffix, output)
        if not matches:
            raise ValueError(f"missing {label}")
        value = float(matches[-1]) * scale
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {label}: {value}")
        values.append(value)
    metrics = dict(zip(OPTIONAL_COLUMNS[backend][:3], (*values, values[1] / fconv_time_us)))
    metrics.update({f"{backend}_{key}": value for key, value in parse_error_stats(output, backend).items()})
    return metrics


def load_existing_rows(directory, include_legacy=False):
    """Load stable CSVs, or seed a missing dtype from older timestamped runs."""
    rows, columns, imported = {}, {}, []
    for dtype in ("FP32", "BF16", "FP16"):
        stable = directory / f"shapes_{dtype}.csv"
        paths = [stable] if stable.is_file() else []
        if not paths and include_legacy:
            paths = sorted(path for path in directory.glob(f"*/shapes_{dtype}.csv")
                           if re.fullmatch(r"\d{8}_\d{6}_\d{6}Z", path.parent.name))
            imported.extend(paths)
        for path in paths:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if "shape" not in (reader.fieldnames or ()):
                    raise ValueError(f"{path}: missing shape column")
                check_measurement_source(reader.fieldnames, path, expected="standalone")
                columns[dtype] = list(dict.fromkeys(columns.get(dtype, []) + reader.fieldnames))
                seen = set()
                for line, row in enumerate(reader, 2):
                    try:
                        row_dtype = DTYPES[str(row.get("dtype") or dtype).strip().upper()]
                        if row_dtype != dtype:
                            raise ValueError(f"expected {dtype}, got {row_dtype}")
                        shapes = parse_shape(row["shape"])
                        bias = parse_bias(row.get("has_bias"))
                        key = (dtype, shapes, bias)
                        if key in seen:
                            raise ValueError("duplicate dtype/shape/bias key")
                        seen.add(key)
                        intensity = float(row.get("arithmetic_intensity") or
                                          2 * math.prod(shapes[2]) * math.prod(shapes[1][1:]) /
                                          sum(map(math.prod, shapes)))
                        if not math.isfinite(intensity) or intensity <= 0:
                            raise ValueError("invalid arithmetic intensity")
                        row.update(dtype=dtype, shape=" ".join(",".join(map(str, s)) for s in shapes),
                                   has_bias=bias, arithmetic_intensity=intensity)
                        rows[key] = {**rows.get(key, {}), **row}
                    except (ValueError, KeyError, TypeError, AttributeError) as error:
                        raise ValueError(f"{path}:{line}: invalid saved result: {error}") from error
    return rows, columns, imported


@contextmanager
def results_lock(directory, dry_run):
    """Reject overlapping writers to the shared result files."""
    if dry_run:
        yield
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".sweep.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another sweep is writing to {directory}; use a different --output-dir") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def merge_result(previous, current, selected):
    """Replace selected measurements without dropping other stored backends."""
    merged = dict(previous or {})
    fields = set(BASE_COLUMNS) | {"error_code", "return_code"}
    for backend in selected:
        fields.update((f"{backend}_tflops", f"{backend}_time_us"))
        if backend == "fconv":
            fields.update((*ERROR_COLUMNS, "speedup", *PREPROCESS_COLUMNS.values()))
        elif backend in OPTIONAL_COLUMNS:
            fields.update(OPTIONAL_COLUMNS[backend])
    merged.update({field: current.get(field, "") for field in fields})
    for backend, ratio in (("fconv", "speedup"),
                           *((name, f"{name}_speedup") for name in OPTIONAL_COLUMNS)):
        if ratio not in merged:
            continue
        try:
            baseline = float(merged.get("conv3d_ops_nn_time_us", ""))
            timing = float(merged.get(f"{backend}_time_us", ""))
            merged[ratio] = baseline / timing if baseline > 0 and timing > 0 else ""
        except (ValueError, TypeError):
            merged[ratio] = ""
    return merged


def save_rows(rows, directory, techniques=(), preserved_columns=None):
    directory.mkdir(parents=True, exist_ok=True)
    for dtype in sorted({row["dtype"] for row in rows}):
        output = directory / f"shapes_{dtype}.csv"
        temporary = output.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            columns = list(dict.fromkeys([
                *(preserved_columns or {}).get(dtype, ()), *result_columns(techniques, dtype),
            ]))
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(
                (row for row in rows if row["dtype"] == dtype),
                key=lambda row: row["arithmetic_intensity"], reverse=True,
            ))
        temporary.replace(output)


def parse_times(output):
    """Use the executable's reported event timings, converting ms to us."""
    times = []
    for label in ("conv3d_ops_nn time", "Fconv time"):
        matches = re.findall(re.escape(label) + r":\s*([^\s]+)\s+ms\b", output)
        if not matches:
            raise ValueError(f"missing {label}")
        value = float(matches[-1]) * 1000
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {label}: {value}")
        times.append(value)
    return times


def parse_measurement(output, backend):
    """Parse one selected technique without assuming another technique ran."""
    label = {"conv3d_ops_nn": "conv3d_ops_nn", "fconv": "Fconv"}.get(backend, backend)
    values = {}
    for metric, suffix, scale in (("tflops", "TFLOP/s", 1), ("time_us", "time", 1000)):
        matches = re.findall(re.escape(label + " " + suffix) + r":\s*([^\s]+)" +
                             (r"\s+ms\b" if metric == "time_us" else ""), output)
        if not matches:
            raise ValueError(f"missing {label} {suffix}")
        value = float(matches[-1]) * scale
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {label} {suffix}: {value}")
        values[metric] = value
    return values


def parse_preprocess_time(output):
    match = re.search(r"^Fconv preprocessing time:\s*(\S+)\s+ms\s*$", output, re.MULTILINE)
    if not match:
        raise ValueError("missing Fconv preprocessing time")
    time_us = float(match[1]) * 1000
    if not math.isfinite(time_us) or time_us < 0:
        raise ValueError(f"invalid Fconv preprocessing time: {match[1]}")
    return time_us


def parse_adapter_stages(output, backend):
    match = re.search(rf"^[ \t]*(?:\*[ \t]+)?{re.escape(backend)} breakdown \(ms\):[ \t]*(.+)$",
                      output, re.MULTILINE)
    if not match:
        raise ValueError(f"missing {backend} timing breakdown")

    times = {}
    for measurement in match[1].split(","):
        label, separator, raw_time = measurement.strip().partition("=")
        if not separator or label not in ADAPTER_STAGES or label in times:
            raise ValueError(f"invalid {backend} stage timing: {measurement.strip()}")
        time_us = float(raw_time) * 1000
        if not math.isfinite(time_us) or time_us < 0:
            raise ValueError(f"invalid {backend} {label} timing: {raw_time}")
        times[label] = time_us
    if times.keys() != ADAPTER_STAGES.keys():
        raise ValueError(f"incomplete {backend} timing breakdown")
    return {f"{backend}_{ADAPTER_STAGES[label]}": value for label, value in times.items()}


def result_columns(techniques, dtype):
    paired = {"conv3d_ops_nn", "fconv"}.issubset(techniques)
    columns = list(COLUMNS if paired else BASE_COLUMNS)
    if not paired:
        if "conv3d_ops_nn" in techniques:
            columns += ["conv3d_ops_nn_tflops", "conv3d_ops_nn_time_us"]
        if "fconv" in techniques:
            columns += ["fconv_tflops", "fconv_time_us", *PREPROCESS_COLUMNS.values()]
    if dtype != "FP32":
        for backend in ("conv3d_catlass", "conv3d_ascendc"):
            if backend not in techniques:
                continue
            columns += [f"{backend}_tflops", f"{backend}_time_us"]
            if "conv3d_ops_nn" in techniques:
                columns += [f"{backend}_speedup", *(f"{backend}_{name}" for name in ERROR_COLUMNS)]
            columns += [f"{backend}_{name}" for name in ADAPTER_STAGES.values()]
    if not paired:
        columns += ["error_code", "return_code", TIMESTAMP_COLUMN]
    return tuple(columns)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="CSV files or folders containing CSVs")
    parser.add_argument(
        "--exe", type=Path,
        default=Path(__file__).resolve().parents[1] / "build/convolution/convolution_benchmark",
        help="Executable (default: build/convolution/convolution_benchmark in this repository)",
    )
    parser.add_argument("--dtype", type=str.upper, choices=("FP32", "BF16", "FP16"),
                        help="Override CSV dtypes (otherwise use dtype column, filename, then FP32)")
    parser.add_argument("--fconv-source", type=Path, help="Fconv Git checkout; defaults to FCONV_SOURCE_PATH or the sibling ops-nn-fconv-9.1.0 checkout")
    parser.add_argument("--output-dir", type=Path, help="Measurement CSV directory (default: results/standalone)")
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments/standalone"),
                        help="Directory for timestamped logs and profiles (default: experiments/standalone)")
    parser.add_argument("--commit-label", help="Optional revision label recorded in run.json")
    parser.add_argument("--rerun-existing", action="store_true",
                        help="Rerun existing dtype/shape/bias rows (default: reuse them and fill missing Fconv preprocessing timings)")
    parser.add_argument("--timeout", type=float, default=600, help="Seconds per benchmark invocation (default: 600)")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and preview commands without requiring the binary or msprof")
    parser.add_argument("--ops-nn", dest="conv3d_ops_nn", action="store_true", help="Benchmark the ops-nn Conv3D baseline")
    parser.add_argument("--profile-ops-nn", action="store_true",
                        help="Profile standalone ops-nn calls with msprof and save stage timings in the sweep CSV")
    parser.add_argument("--fconv", action="store_true", help="Benchmark Fconv and time input, weights, and combined preprocessing")
    parser.add_argument("--catlass", dest="conv3d_catlass", action="store_true", help="Benchmark conv3d_catlass for BF16/FP16 with bias (FP32 and no-bias are unavailable)")
    parser.add_argument("--ascendc", dest="conv3d_ascendc", action="store_true", help="Benchmark the official Ascend C Conv3D API (BF16/FP16)")
    args = parser.parse_args(argv)
    selected = {name for name in TECHNIQUES if getattr(args, name)}
    if not selected:
        selected = set(TECHNIQUES)
    if args.profile_ops_nn and "conv3d_ops_nn" not in selected:
        parser.error("--profile-ops-nn requires ops-nn to be selected")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    exe = args.exe.expanduser().resolve()
    try:
        cases = read_cases([path.expanduser() for path in args.inputs], args.dtype)
        source = Path(args.fconv_source or os.environ.get("FCONV_SOURCE_PATH") or
                      Path(__file__).resolve().parents[2] / "ops-nn-fconv-9.1.0").expanduser().resolve()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output_dir = (args.output_dir or Path("results/standalone")).expanduser().resolve()
    targets = {output_dir / f"shapes_{dtype}.csv" for dtype, _, _ in cases}
    for source_path in args.inputs:
        path = source_path.expanduser().resolve()
        if path == output_dir or path in targets:
            parser.error("Use a separate --output-dir to avoid overwriting the input shapes.")
    try:
        with results_lock(output_dir, args.dry_run):
            return run_cases(args, cases, selected, exe, source, output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


def run_cases(args, cases, selected, exe, source, output_dir):
    rows, preserved_columns, imported = load_existing_rows(output_dir, include_legacy=not args.output_dir)
    backfill = {
        case for case in cases if case in rows and rows[case].get("fconv_time_us")
        and any(not rows[case].get(column) for column in PREPROCESS_COLUMNS.values())
    } if "fconv" in selected and not args.rerun_existing else set()
    profile_cases = {
        case for case in cases if args.rerun_existing
        or any(rows.get(case, {}).get(column, "") in ("", None) for column in OPS_NN_PROFILE_COLUMNS)
    } if args.profile_ops_nn else set()
    msprof = shutil.which("msprof") if profile_cases else None
    if profile_cases and not msprof and not args.dry_run:
        raise ValueError("msprof is unavailable; source the CANN environment")
    pending = args.rerun_existing or bool(backfill or profile_cases) or any(case not in rows for case in cases)
    if pending and not args.dry_run and (not exe.is_file() or not os.access(exe, os.X_OK)):
        raise ValueError(f"Executable not found or not executable: {exe}")
    shape_check = load_shape_check(source) if pending and "fconv" in selected else (lambda *_: None)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    raw_dir = args.experiments_dir.expanduser().resolve() / timestamp
    log_path = raw_dir / "sweep.log"
    if args.commit_label:
        print(f"Commit label: {args.commit_label}")
    print(f"Results: {output_dir}\nLog: {log_path}")
    if imported:
        print(f"Reusing saved rows from {len(imported)} legacy CSV(s); latest run wins duplicate keys.")
        if not args.dry_run:
            save_rows(list(rows.values()), output_dir, (), preserved_columns)
    if not args.dry_run and pending:
        raw_dir.mkdir(parents=True, exist_ok=False)
    if args.profile_ops_nn:
        for dtype in {case[0] for case in cases}:
            preserved_columns[dtype] = list(dict.fromkeys([
                *preserved_columns.get(dtype, ()), *result_columns(selected, dtype), *OPS_NN_PROFILE_COLUMNS,
            ]))
    runs = []
    for index, (dtype, shapes, has_bias) in enumerate(cases, 1):
        key = (dtype, shapes, has_bias)
        reason = shape_check(*shapes[:2]) if "fconv" in selected else None
        reuse_row = key in rows and not args.rerun_existing
        backfill_preprocess = key in backfill and not reason
        profile_ops_nn = key in profile_cases
        if reuse_row and not (backfill_preprocess or profile_ops_nn):
            print(f"[{index}/{len(cases)}] Skipping existing row: {dtype} | "
                  f"{' '.join(','.join(map(str, s)) for s in shapes)} | bias={has_bias}", flush=True)
            continue
        shape_args = [",".join(map(str, shape)) for shape in shapes]
        skipped = []
        if reason:
            skipped.append(f"fconv skipped: {reason}")
        case_selected = selected - {"fconv"} if reason else selected
        if "conv3d_catlass" in selected and not has_bias:
            skipped.append("conv3d_catlass skipped: convolution without bias is not supported")
            case_selected = case_selected - {"conv3d_catlass"}
        if dtype == "FP32":
            for backend in sorted(selected & set(OPTIONAL_COLUMNS)):
                skipped.append(f"{backend} skipped: FP32 is not available")
            case_selected = case_selected - set(OPTIONAL_COLUMNS)
        command = [str(exe), *shape_args, dtype.lower(), "--bias" if has_bias else "--no-bias"]
        profile_dir = raw_dir / "ops_nn_profiles" / f"{index:05d}"
        profile_command = (
            [msprof or "msprof", f"--output={profile_dir}", "--task-time=on",
             f"--application={shlex.join([*command, '--ops-nn'])}"] if profile_ops_nn else None
        )
        preprocess_commands = {}
        if "fconv" in case_selected and (not reuse_row or backfill_preprocess):
            preprocess_commands = {
                stage: [*command, "--fconv", f"--preprocess-only={stage}"]
                for stage, column in PREPROCESS_COLUMNS.items()
                if not backfill_preprocess or not rows[key].get(column)
            }
        for backend in TECHNIQUES:
            if backend not in case_selected:
                continue
            command.append("--" + {"conv3d_ops_nn": "ops-nn", "fconv": "fconv"}.get(
                backend, backend.removeprefix("conv3d_")))
        for message in skipped:
            print(message + ".", flush=True)
        if not reuse_row:
            print(f"[{index}/{len(cases)}] {shlex.join(command)}", flush=True)
        if profile_command:
            print(f"[{index}/{len(cases)}] {shlex.join(profile_command)}", flush=True)
        for preprocess_command in preprocess_commands.values():
            print(f"[{index}/{len(cases)}] {shlex.join(preprocess_command)}", flush=True)
        if args.dry_run:
            continue
        inputs, weights, outputs = shapes
        flops = 2 * math.prod(outputs) * math.prod(weights[1:])
        all_columns = set(COLUMNS)
        for columns in OPTIONAL_COLUMNS.values():
            all_columns.update(columns)
        row = dict.fromkeys(all_columns, "")
        row.update(dtype=dtype, shape=" ".join(shape_args), has_bias=has_bias,
                   arithmetic_intensity=flops / sum(map(math.prod, shapes)))
        record = {"case": index, "command": None if reuse_row else command,
                  "preprocess_commands": preprocess_commands, "preprocess_errors": {},
                  "log": log_path.name, "error": None,
                  "skip_reason": "; ".join(skipped) or None}
        if profile_command:
            record["ops_nn_profile_command"] = profile_command
        output = ""
        try:
            if not case_selected:
                output = "SKIPPED: " + "; ".join(skipped) + "\n"
            elif not reuse_row:
                completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, errors="replace", timeout=args.timeout)
                output = ("\n".join(skipped) + ("\n" if skipped else "")) + completed.stdout
                codes = re.findall(r"\bERROR:\s*(-?\d+)\b", output)
                row["error_code"] = int(codes[-1]) if codes else completed.returncode
                row["return_code"] = completed.returncode
                plugin_error = completed.returncode == 500001 % 256 and any(
                    f"{backend} execution error:" in output for backend in OPTIONAL_COLUMNS
                )
                if completed.returncode and not plugin_error:
                    raise ValueError(f"executable exited with code {completed.returncode}")
                for backend in OPTIONAL_COLUMNS:
                    failure = re.search(re.escape(backend) + r" execution error:\s*(.+)", output)
                    if backend in case_selected and failure:
                        record["error"] = "; ".join(filter(None, (record["error"], failure.group(0))))
                measurements = {}
                for backend in case_selected:
                    if backend in OPTIONAL_COLUMNS and (
                        f"{backend} skipped:" in output or f"{backend} FP32 is not available" in output
                    ):
                        continue
                    try:
                        measurements[backend] = parse_measurement(output, backend)
                        row[f"{backend}_tflops"] = measurements[backend]["tflops"]
                        row[f"{backend}_time_us"] = measurements[backend]["time_us"]
                        if backend in OPTIONAL_COLUMNS:
                            row.update(parse_adapter_stages(output, backend))
                    except ValueError as error:
                        record["error"] = "; ".join(filter(None, (record["error"], str(error))))
                if "conv3d_ops_nn" in measurements:
                    baseline = measurements["conv3d_ops_nn"]["time_us"]
                    for backend in selected - {"conv3d_ops_nn"}:
                        if backend not in measurements:
                            continue
                        speedup_key = "speedup" if backend == "fconv" else f"{backend}_speedup"
                        row[speedup_key] = baseline / measurements[backend]["time_us"]
                        try:
                            errors = parse_error_stats(output, "Fconv" if backend == "fconv" else backend)
                            prefix = "" if backend == "fconv" else backend + "_"
                            row.update({prefix + key: value for key, value in errors.items()})
                        except ValueError as error:
                            record["error"] = "; ".join(filter(None, (record["error"], str(error))))
        except subprocess.TimeoutExpired as error:
            output = error.stdout or b""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            record["error"] = f"timeout after {args.timeout}s"
        except (OSError, ValueError) as error:
            record["error"] = str(error)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"----- [{index}/{len(cases)}] {dtype} -----\n")
            if not reuse_row:
                log.write(shlex.join(command) + "\n")
                log.write(output.rstrip("\n") + "\n")
            if record["error"]:
                log.write(f"ERROR: {record['error']}\n")
            for stage, preprocess_command in preprocess_commands.items():
                log.write(shlex.join(preprocess_command) + "\n")
                preprocess_output = ""
                try:
                    preprocessed = subprocess.run(preprocess_command, stdout=subprocess.PIPE,
                                                  stderr=subprocess.STDOUT, text=True, errors="replace",
                                                  timeout=args.timeout)
                    preprocess_output = preprocessed.stdout
                    if preprocessed.returncode:
                        raise ValueError(f"executable exited with code {preprocessed.returncode}")
                    row[PREPROCESS_COLUMNS[stage]] = parse_preprocess_time(preprocess_output)
                except subprocess.TimeoutExpired as error:
                    preprocess_output = error.stdout or ""
                    if isinstance(preprocess_output, bytes):
                        preprocess_output = preprocess_output.decode(errors="replace")
                    record["preprocess_errors"][stage] = f"timeout after {args.timeout}s"
                except (OSError, ValueError) as error:
                    record["preprocess_errors"][stage] = str(error)
                log.write(preprocess_output.rstrip("\n") + "\n")
                if stage in record["preprocess_errors"]:
                    log.write(f"ERROR: Fconv preprocessing ({stage}): {record['preprocess_errors'][stage]}\n")
            profile_metrics = {}
            if profile_command:
                log.write(shlex.join(profile_command) + "\n")
                try:
                    profile_dir.mkdir(parents=True)
                    completed = subprocess.run(profile_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               text=True, errors="replace", timeout=args.timeout)
                    log.write(completed.stdout.rstrip("\n") + "\n")
                    if completed.returncode:
                        raise ValueError(f"msprof exited with code {completed.returncode}")
                    parse_measurement(completed.stdout, "conv3d_ops_nn")
                    profile_metrics = summarize_ops_nn_profile(profile_dir, dtype, shapes, has_bias)
                except subprocess.TimeoutExpired as error:
                    partial = error.stdout or ""
                    log.write(partial.decode(errors="replace") if isinstance(partial, bytes) else partial)
                    record["ops_nn_profile_error"] = f"timeout after {args.timeout}s"
                except (OSError, ValueError, csv.Error) as error:
                    record["ops_nn_profile_error"] = str(error)
                if "ops_nn_profile_error" in record:
                    log.write(f"ERROR: ops-nn profiling: {record['ops_nn_profile_error']}\n")
            log.write("\n")
        if reuse_row:
            for stage in preprocess_commands:
                column = PREPROCESS_COLUMNS[stage]
                rows[key][column] = row[column]
        else:
            rows[key] = merge_result(rows.get(key), row, selected)
        if profile_command:
            rows[key].update({column: profile_metrics.get(column, "") for column in OPS_NN_PROFILE_COLUMNS})
        rows[key][TIMESTAMP_COLUMN] = datetime.now(timezone.utc).isoformat()
        runs.append(record)
        save_rows(list(rows.values()), output_dir, selected, preserved_columns)
        (raw_dir / "run.json").write_text(json.dumps({
            "commit_label": args.commit_label, "fconv_source": str(source) if source else None,
            "techniques": sorted(selected),
            **{technique: technique in selected for technique in TECHNIQUES},
            "inputs": [str(path.resolve()) for path in args.inputs],
            "results_dir": str(output_dir), "runs": runs,
            "rerun_existing": args.rerun_existing,
        }, indent=2) + "\n", encoding="utf-8")
    return 1 if any(run["error"] or run["preprocess_errors"] or run.get("ops_nn_profile_error")
                    for run in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
