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
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import artifact_paths


ERROR_COLUMNS = ("elements", "nonfinite_errors", "mean_abs_error", "variance_abs_error")
COLUMNS = ("dtype", "shape", "has_bias", "arithmetic_intensity", "conv3d_ops_nn_tflops", "fconv_tflops", "speedup",
           "conv3d_ops_nn_time_us", "fconv_time_us", *ERROR_COLUMNS, "error_code", "return_code")
OPTIONAL_COLUMNS = {
    backend: (f"{backend}_tflops", f"{backend}_time_us", f"{backend}_speedup",
              *(f"{backend}_{name}" for name in ERROR_COLUMNS))
    for backend in ("conv3d_catlass", "conv3d_ascendc", "conv3d_flaggems")
}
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
        r"nonfinite errors=(\d+), mean abs error=([^,\s]+), variance abs error=([^\s]+)", output,
    )
    if not match:
        raise ValueError(f"missing {backend} error statistics")
    elements, nonfinite, mean, variance = match.groups()
    elements, nonfinite = int(elements), int(nonfinite)
    mean, variance = float(mean), float(variance)
    if not 0 <= nonfinite <= elements or any(math.isnan(v) or v < 0 for v in (mean, variance)):
        raise ValueError(f"invalid {backend} error statistics")
    if nonfinite and not (math.isinf(mean) and math.isinf(variance)):
        raise ValueError(f"nonfinite {backend} errors require infinite statistics")
    if not nonfinite and not all(math.isfinite(v) for v in (mean, variance)):
        raise ValueError(f"invalid {backend} error statistics")
    return dict(zip(ERROR_COLUMNS, (elements, nonfinite, mean, variance)))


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


def save_rows(rows, directory, backends=()):
    directory.mkdir(parents=True, exist_ok=True)
    for dtype in sorted({row["dtype"] for row in rows}):
        output = directory / f"shapes_{dtype}.csv"
        temporary = output.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            columns = COLUMNS
            for backend in backends:
                if dtype != "FP32" or backend == "conv3d_flaggems":
                    columns += OPTIONAL_COLUMNS[backend]
            writer = csv.DictWriter(handle, fieldnames=columns)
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
    parser.add_argument("--output-dir", type=Path, help="Override the results subdirectory")
    parser.add_argument("--timeout", type=float, default=600, help="Seconds per shape (default: 600)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print commands without running or writing files")
    parser.add_argument("--conv3d_catlass", action="store_true", help="Also benchmark conv3d_catlass for BF16/FP16 with bias (FP32 and no-bias are unavailable)")
    parser.add_argument("--conv3d_ascendc", action="store_true", help="Also benchmark the official Ascend C Conv3D API (BF16/FP16)")
    parser.add_argument("--conv3d_flaggems", action="store_true", help="Also benchmark FlagGems (requires Ascend FlagTree/Triton and FlagGems)")
    args = parser.parse_args(argv)
    optional = {name: getattr(args, name) for name in OPTIONAL_COLUMNS}
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    exe = args.exe.expanduser().resolve()
    try:
        cases = read_cases([path.expanduser() for path in args.inputs], args.dtype)
        if not exe.is_file() or not os.access(exe, os.X_OK):
            raise ValueError(f"Executable not found or not executable: {exe}")
        source = Path(args.fconv_source or os.environ.get("FCONV_SOURCE_PATH") or
                      Path(__file__).resolve().parents[2] / "ops-nn-fconv-9.1.0").expanduser().resolve()
        os.environ["FCONV_SOURCE_PATH"] = str(source)
        shape_check = load_shape_check(source)
        label = artifact_paths.commit_label()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    raw_dir = artifact_paths.REPO_DIR / f"experiments_{label}" / "fconv_sweep" / timestamp
    output_dir = (args.output_dir.expanduser().resolve() if args.output_dir else
                  artifact_paths.REPO_DIR / f"results_{label}" / "fconv_sweep" / timestamp)
    log_path = raw_dir / "sweep.log"
    print(f"Commit label: {label}\nResults: {output_dir}\nLog: {log_path}")
    if not args.dry_run:
        raw_dir.mkdir(parents=True, exist_ok=False)
    rows, runs = [], []
    for index, (dtype, shapes, has_bias) in enumerate(cases, 1):
        shape_args = [",".join(map(str, shape)) for shape in shapes]
        command = [str(exe), *shape_args, dtype.lower(), "--bias" if has_bias else "--no-bias"]
        for backend, enabled in optional.items():
            if enabled:
                if backend == "conv3d_catlass" and not has_bias:
                    print("conv3d_catlass skipped: convolution without bias is not supported; keeping conv3d_ops_nn/Fconv measurements.", flush=True)
                else:
                    command.append(f"--{backend}")
        print(f"[{index}/{len(cases)}] {shlex.join(command)}", flush=True)
        reason = shape_check(*shapes[:2])
        if args.dry_run:
            continue
        inputs, weights, outputs = shapes
        flops = 2 * math.prod(outputs) * math.prod(weights[1:])
        row = dict.fromkeys(COLUMNS, "")
        row.update(dtype=dtype, shape=" ".join(shape_args), has_bias=has_bias,
                   arithmetic_intensity=flops / sum(map(math.prod, shapes)))
        record = {"case": index, "command": command, "log": log_path.name, "error": None,
                  "skip_reason": reason}
        output = ""
        try:
            if reason:
                output = f"SKIPPED: {reason}\n"
            else:
                completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, errors="replace", timeout=args.timeout)
                output = completed.stdout
                codes = re.findall(r"\bERROR:\s*(-?\d+)\b", output)
                row["error_code"] = int(codes[-1]) if codes else completed.returncode
                row["return_code"] = completed.returncode
                row.update(parse_error_stats(output))
                metrics = parse_metrics(output, completed.returncode)
                times = parse_times(output)
                row.update(zip(("conv3d_ops_nn_tflops", "fconv_tflops", "speedup", "conv3d_ops_nn_time_us", "fconv_time_us"),
                               (*metrics, *times)))
                for backend, enabled in optional.items():
                    if not enabled or (backend == "conv3d_catlass" and not has_bias):
                        continue
                    if dtype == "FP32" and backend != "conv3d_flaggems":
                        print(f"{backend} FP32 is not available; keeping conv3d_ops_nn/Fconv measurements.", flush=True)
                        continue
                    try:
                        row.update(parse_optional_metrics(output, row["fconv_time_us"], backend))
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
            log.write(shlex.join(command) + "\n")
            log.write(output.rstrip("\n") + "\n")
            if record["error"]:
                log.write(f"ERROR: {record['error']}\n")
            log.write("\n")
        rows.append(row)
        runs.append(record)
        save_rows(rows, output_dir, [name for name, enabled in optional.items() if enabled])
        (raw_dir / "run.json").write_text(json.dumps({
            "commit_label": label, "fconv_source": str(source) if source else None,
            **optional,
            "inputs": [str(path.resolve()) for path in args.inputs],
            "results_dir": str(output_dir), "runs": runs,
        }, indent=2) + "\n", encoding="utf-8")
    return 1 if any(run["error"] for run in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
