#!/usr/bin/env python3

import argparse
from math import prod
import sys
import re
from collections.abc import Callable
from pathlib import Path

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import (
    analysis_roots, discover_files,
    experiments_dir as default_experiments_dir, relative_path, results_dir,
)

from analysis.trace_shapes import (
    CONVOLUTION_SETTING_COLUMNS, clean_shape_string, in_trace_comparison_scope,
)

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.ticker import FixedLocator, FuncFormatter
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing analysis dependency: {error.name}. "
        "Install numpy, pandas, and matplotlib before running this script."
    ) from error


from analysis.layout_overhead import conv3d_ops_nn_layout_assignments, convolution_trace_shape
from analysis.manifest_query import artifact_matches_queries, parse_queries


MARKERSIZE = 10
POINT_ALPHA = 0.65
CONV3D_OPS_NN_KERNEL_NAME = "Conv3DV2"
FCONV_KERNEL_NAME = "Fconv"
SUPPORTED_KERNELS = (CONV3D_OPS_NN_KERNEL_NAME, FCONV_KERNEL_NAME)
SUPPORTED_DTYPES = ("FLOAT", "BF16", "FP16")
CLI_DTYPE_TO_PROFILER_DTYPE = {
    "FP32": "FLOAT",
    "BF16": "BF16",
    "FP16": "FP16",
}
PROFILER_DTYPE_DISPLAY_NAMES = {
    "FLOAT": "FP32",
    "BF16": "BF16",
    "FP16": "FP16",
}
MMAD_PEAKS = {
    "FLOAT": ("HF32", 135.058),
    "BF16": ("BF16", 270.152),
    "FP16": ("FP16", 270.124),
}
DTYPE_ALIASES = {
    "FLOAT": {"FLOAT", "DT_FLOAT", "FLOAT32", "FP32"},
    "BF16": {"BF16", "DT_BF16", "BFLOAT16", "DT_BFLOAT16"},
    "FP16": {"FP16", "DT_FP16", "FLOAT16", "DT_FLOAT16", "HALF", "DT_HALF"},
}
CONV3D_OPS_NN_INPUT_FORMATS = {
    "NDC1HWC0:1;FRACTAL_Z_3D:1",
    "NDC1HWC0:1;FRACTAL_Z_3D:1;ND",
    "NCDHW;NCDHW",
    "NCDHW;NCDHW;ND",
}
KERNEL_STYLES = {
    CONV3D_OPS_NN_KERNEL_NAME: {"color": "red", "marker": "o"},
    FCONV_KERNEL_NAME: {"color": "green", "marker": "^"},
}
KERNEL_DISPLAY_NAMES = {
    CONV3D_OPS_NN_KERNEL_NAME: "ops-nn",
    FCONV_KERNEL_NAME: "Fconv",
}
GROUP_COL = "Joined Shapes"
KERNEL_COL = "Kernel"
BIAS_COL = "has_bias"
DTYPE_COL = "Dtype"
INTENSITY_COL = "Arithmetic Intensity"
KERNEL_VOLUME_COL = "Kernel Volume"
REDUCTION_SIZE_COL = "Reduction Size"
TRACE_OVERHEAD_COLUMNS = ("conv3d_ops_nn_preprocessing_us", "conv3d_ops_nn_postprocessing_us")
SHAPE_COLUMNS = (
    "dtype",
    "shape",
    "has_bias",
    "arithmetic_intensity",
    "conv3d_ops_nn_tflops",
    "fconv_tflops",
    "speedup",
    "conv3d_ops_nn_time_us",
    "fconv_time_us",
    *TRACE_OVERHEAD_COLUMNS,
)
CSV_COLUMNS = {
    *CONVOLUTION_SETTING_COLUMNS,
    "Output Formats",
    "Device_id", "Device ID", "Device Id",
    "Stream ID", "Stream Id", "Stream_id",
    "Task Duration(us)",
    "Duration(us)",
    "Op Name",
    "Name",
    "OP Type",
    "Type",
    "Input Formats",
    "Input Data Types",
    "Input Dtypes",
    "Input DTypes",
    "Input Shapes",
    "Output Data Types",
    "Output Dtypes",
    "Output DTypes",
    "Output Shapes",
}


def add_sweep_fallback_arguments(parser: argparse.ArgumentParser) -> None:
    fallback = parser.add_mutually_exclusive_group()
    fallback.add_argument(
        "--sweep-fallback", type=Path, metavar="CSV",
        help="Override the matching fconv_sweep/shapes_<DTYPE>.csv used for missing trace timings.",
    )
    fallback.add_argument(
        "--no-sweep-fallback", action="store_true",
        help="Use only trace measurements.",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare conv3d_ops_nn and Fconv convolution throughput.")
    parser.add_argument(
        "--fconv-experiments-dir", type=Path, metavar="DIR",
        help="Fconv runs (default: experiments_<commit_label>).",
    )
    parser.add_argument(
        "--conv3d_ops_nn-experiments-dir", type=Path, metavar="DIR",
        help="conv3d_ops_nn runs (default: sibling experiments_conv3d_ops_nn directory).",
    )
    parser.add_argument("--output", type=Path, metavar="PATH", help="Plot path; dtype suffix added.")
    parser.add_argument(
        "--dtype", type=str.upper, choices=tuple(CLI_DTYPE_TO_PROFILER_DTYPE),
        help="Only this dtype (default: all).",
    )
    parser.add_argument(
        "--shapes-csv", nargs="?", type=Path, const=True, default=True, metavar="PATH",
        help="Shape CSV path. In fallback mode, an explicit path exports the merged measurements.",
    )
    parser.add_argument(
        "--limit", type=int, metavar="N",
        help="Process at most N inference trace files per experiments directory.",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Only analyze traces whose run.json matches KEY=VALUE. KEY may be "
            "a dotted path or an unqualified field name. Repeat for AND queries."
        ),
    )
    add_sweep_fallback_arguments(parser)
    parser.add_argument(
        "--trace-shapes-csv", type=Path, metavar="CSV",
        help="Use an existing trace shape CSV instead of raw traces.",
    )
    args = parser.parse_args()
    if args.trace_shapes_csv and (
        args.query or args.limit is not None
        or args.fconv_experiments_dir or args.conv3d_ops_nn_experiments_dir
    ):
        parser.error("--trace-shapes-csv replaces raw trace inputs")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")
    return args


def selected_dtypes(dtype: str | None) -> tuple[str, ...]:
    """Return profiler dtype names selected by the command-line option."""
    if dtype is None:
        return SUPPORTED_DTYPES
    return (CLI_DTYPE_TO_PROFILER_DTYPE[dtype],)


def dtype_display_name(dtype: str) -> str:
    """Return the user-facing name for a profiler dtype."""
    return PROFILER_DTYPE_DISPLAY_NAMES[dtype]


def dtype_selection_label(dtypes: tuple[str, ...]) -> str:
    """Return a readable label for one or more selected profiler dtypes."""
    return "/".join(dtype_display_name(dtype) for dtype in dtypes)


def integer(values) -> list[int]:
    return [int(x.strip()) for x in values]


def direct_conv_flops(input_shapes, output_shapes) -> int:
    """Calculate FLOPs for direct NCDHW and OIDHW profiler shapes."""
    input_parts = clean_shape_string(input_shapes).split(";")
    if len(input_parts) < 2:
        raise ValueError(f"Invalid direct convolution input shapes: {input_shapes}")

    inputs = integer(input_parts[0].split(","))
    weights = integer(input_parts[1].split(","))
    outputs = integer(clean_shape_string(output_shapes).split(","))
    if len(inputs) != 5 or len(weights) != 5 or len(outputs) != 5:
        raise ValueError(f"Invalid direct convolution shapes: {input_shapes}")
    if inputs[0] != outputs[0] or weights[0] != outputs[1]:
        raise ValueError(f"Inconsistent direct convolution shapes: {input_shapes}")

    reduction_size = prod(weights[1:])
    return 2 * prod(outputs) * reduction_size


def shape_sort_metrics(shape: str, flops: int) -> tuple[float, int, int]:
    """Return intensity, kernel volume, and reduction size for a canonical shape."""
    dimensions = [
        integer(group.split(","))
        for group in re.findall(r"\(([^()]*)\)", shape)
    ]
    if len(dimensions) != 3 or any(len(values) != 5 for values in dimensions):
        raise ValueError(f"Invalid canonical convolution shape: {shape}")

    inputs, weights, outputs = dimensions
    elements_moved = prod(inputs) + prod(weights) + prod(outputs)
    if elements_moved <= 0:
        raise ValueError(f"Convolution shape has no tensor elements: {shape}")

    kernel_volume = prod(weights[2:])
    reduction_size = prod(weights[1:])
    intensity = flops / elements_moved
    return intensity, kernel_volume, reduction_size


def csv_shape(shape: str) -> str:
    """Format a canonical convolution shape for command-line reuse."""
    dimensions = re.findall(r"\(([^()]*)\)", shape)
    if len(dimensions) != 3:
        raise ValueError(f"Invalid canonical convolution shape: {shape}")
    return " ".join(dimensions)


def logarithmic_ticks(values: np.ndarray) -> tuple[list[float], float, float]:
    """Create labeled 1-2-5 logarithmic divisions covering positive values."""
    positive = values[np.isfinite(values) & (values > 0)]
    if len(positive) == 0:
        raise ValueError("Arithmetic intensity contains no positive finite values")

    minimum = float(positive.min())
    maximum = float(positive.max())
    first_decade = int(np.floor(np.log10(minimum))) - 1
    last_decade = int(np.ceil(np.log10(maximum))) + 1
    candidates = sorted(
        factor * 10.0**decade
        for decade in range(first_decade, last_decade + 1)
        for factor in (1.0, 2.0, 5.0)
    )
    lower_index = max(
        index for index, candidate in enumerate(candidates) if candidate <= minimum
    )
    upper_index = min(
        index for index, candidate in enumerate(candidates) if candidate >= maximum
    )
    if lower_index == upper_index:
        lower_index = max(0, lower_index - 1)
        upper_index = min(len(candidates) - 1, upper_index + 1)
    ticks = candidates[lower_index : upper_index + 1]
    return ticks, ticks[0], ticks[-1]


def format_logarithmic_tick(value: float, _position: int) -> str:
    if value >= 10_000 or value < 0.001:
        return f"{value:.0e}"
    return f"{value:g}"


def speedup_logarithmic_ticks(
    values: np.ndarray,
) -> tuple[list[float], float, float]:
    """Create dense labeled logarithmic divisions for speedup values."""
    positive = values[np.isfinite(values) & (values > 0)]
    if len(positive) == 0:
        return [0.5, 0.75, 1.0, 1.5, 2.0], 0.5, 2.0

    minimum = min(float(positive.min()), 1.0)
    maximum = max(float(positive.max()), 1.0)
    first_decade = int(np.floor(np.log10(minimum))) - 1
    last_decade = int(np.ceil(np.log10(maximum))) + 1
    candidates = sorted(
        factor * 10.0**decade
        for decade in range(first_decade, last_decade + 1)
        for factor in (1.0, 1.5, 2.0, 3.0, 5.0, 7.5)
    )
    lower_index = max(
        index for index, candidate in enumerate(candidates) if candidate <= minimum
    )
    upper_index = min(
        index for index, candidate in enumerate(candidates) if candidate >= maximum
    )

    # Include one labeled division beyond the data on each side so tightly
    # clustered speedups still have enough visual scale context.
    lower_index = max(0, lower_index - 1)
    upper_index = min(len(candidates) - 1, upper_index + 1)
    ticks = candidates[lower_index : upper_index + 1]
    return ticks, ticks[0], ticks[-1]


def required_column(df: pd.DataFrame, candidates: tuple[str, ...], path: Path) -> str:
    for column in candidates:
        if column in df.columns:
            return column
    raise ValueError(f"{path} is missing one of these columns: {candidates}")


def trace_columns(
    df: pd.DataFrame, path: Path
) -> tuple[str, str, str, str, str]:
    duration_col = required_column(df, ("Task Duration(us)", "Duration(us)"), path)
    name_col = required_column(df, ("Op Name", "Name"), path)
    type_col = required_column(df, ("OP Type", "Type"), path)
    required = {"Input Formats", "Input Shapes", "Output Shapes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    input_dtypes_col = required_column(
        df,
        ("Input Data Types", "Input Dtypes", "Input DTypes"),
        path,
    )
    output_dtypes_col = required_column(
        df,
        ("Output Data Types", "Output Dtypes", "Output DTypes"),
        path,
    )
    return duration_col, name_col, type_col, input_dtypes_col, output_dtypes_col


def primary_profiler_dtype(value: object) -> str | None:
    """Return the dtype of the primary tensor in a profiler dtype list."""
    primary = str(value).split(";", 1)[0].strip().upper()
    for dtype, aliases in DTYPE_ALIASES.items():
        if primary in aliases:
            return dtype
    return None


def row_dtype(input_dtypes: object, output_dtypes: object) -> str | None:
    """Return the common primary input/output dtype for a profiler row.

    Profiler input lists include auxiliary convolution operands, whose dtype may
    differ from the activation dtype (for example, an FP32 bias in a BF16
    Conv3DV2 row).  Those auxiliary dtypes must not hide the convolution point.
    """
    input_dtype = primary_profiler_dtype(input_dtypes)
    output_dtype = primary_profiler_dtype(output_dtypes)
    return input_dtype if input_dtype == output_dtype else None


def dtype_output_path(base_path: Path, dtype: str) -> Path:
    """Append a dtype to a plot or table filename before its extension."""
    label = dtype_display_name(dtype)
    return base_path.with_name(f"{base_path.stem}_{label}{base_path.suffix}")


def kernel_masks(
    df: pd.DataFrame, type_col: str, name_col: str
) -> tuple[np.ndarray, np.ndarray]:
    op_types = df[type_col].astype(str).str.strip().str.casefold()
    op_names = df[name_col].astype(str).str.strip().str.casefold()
    conv3d_ops_nn_name = CONV3D_OPS_NN_KERNEL_NAME.casefold()
    fconv_name = FCONV_KERNEL_NAME.casefold()
    is_conv3d_ops_nn = ((op_types == conv3d_ops_nn_name) | (op_names == conv3d_ops_nn_name)).to_numpy()
    is_fconv = ((op_types == fconv_name) | (op_names == fconv_name)).to_numpy()
    return is_conv3d_ops_nn, is_fconv


def summarize_trace(
    path: Path,
    experiments_dir: Path,
    durations: np.ndarray,
    is_conv3d_ops_nn: np.ndarray,
    is_fconv: np.ndarray,
    assignments: dict[int, set[int]],
) -> dict[str, object]:
    total_us = durations.sum()
    overhead_positions = set().union(*assignments.values()) if assignments else set()
    overhead_us = (
        durations[list(overhead_positions)].sum() if overhead_positions else 0.0
    )
    conv3d_ops_nn_conv_us = durations[is_conv3d_ops_nn].sum() + overhead_us
    fconv_us = durations[is_fconv].sum()
    conv_us = conv3d_ops_nn_conv_us + fconv_us

    return {
        "trace": relative_path(path, experiments_dir),
        "total_ms": total_us / 1e3,
        "conv_ms": conv_us / 1e3,
        "conv_%": 100 * conv_us / total_us if total_us else 0.0,
        "conv3d_ops_nn_conv_ms": conv3d_ops_nn_conv_us / 1e3,
        "conv3d_ops_nn_conv_%": 100 * conv3d_ops_nn_conv_us / total_us if total_us else 0.0,
        "fconv_ms": fconv_us / 1e3,
        "fconv_%": 100 * fconv_us / total_us if total_us else 0.0,
    }


def load_trace(
    path: Path,
    experiments_dir: Path,
    shape_cache: dict[str, tuple[int, float, int, int]],
    dtypes: tuple[str, ...] = SUPPORTED_DTYPES,
) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(path, usecols=lambda column: column in CSV_COLUMNS).reset_index(
        drop=True
    )
    (
        duration_col,
        name_col,
        type_col,
        input_dtypes_col,
        output_dtypes_col,
    ) = trace_columns(df, path)
    durations = pd.to_numeric(df[duration_col], errors="coerce").fillna(0).to_numpy()
    is_conv3d_ops_nn, is_fconv = kernel_masks(df, type_col, name_col)
    trace_rows = df.to_dict("records")
    assignments, ambiguous = conv3d_ops_nn_layout_assignments(
        trace_rows, np.flatnonzero(is_conv3d_ops_nn), name_col, type_col
    )
    summary = summarize_trace(
        path, experiments_dir, durations, is_conv3d_ops_nn, is_fconv, assignments
    )

    formats = df["Input Formats"].astype(str).str.strip().to_numpy()
    convolution_positions = np.flatnonzero(is_conv3d_ops_nn | is_fconv)
    row_dtypes = np.full(len(df), None, dtype=object)
    input_dtypes = df[input_dtypes_col].to_numpy()
    output_dtypes = df[output_dtypes_col].to_numpy()
    for position in convolution_positions:
        row_dtypes[position] = row_dtype(
            input_dtypes[position], output_dtypes[position]
        )
    has_selected_dtype = np.isin(row_dtypes, dtypes)
    valid_conv3d_ops_nn = is_conv3d_ops_nn & has_selected_dtype & np.isin(
        formats, list(CONV3D_OPS_NN_INPUT_FORMATS)
    )
    valid_fconv = is_fconv & has_selected_dtype & np.isin(formats, ["ND;ND", "ND;ND;ND"])
    positions = np.flatnonzero((valid_conv3d_ops_nn | valid_fconv) & (durations > 0))
    records: list[dict[str, object]] = []

    for position in positions:
        if position in ambiguous:
            continue
        kernel = FCONV_KERNEL_NAME if valid_fconv[position] else CONV3D_OPS_NN_KERNEL_NAME
        conversions = assignments.get(position, ())
        try:
            shape, has_bias = convolution_trace_shape(trace_rows, position, conversions)
            if not in_trace_comparison_scope(shape, trace_rows[position]):
                continue
            if shape not in shape_cache:
                input_shape, weight_shape, output_shape = re.findall(r"\(([^()]*)\)", shape)
                flops = direct_conv_flops(f"{input_shape};{weight_shape}", output_shape)
                intensity, kernel_volume, reduction_size = shape_sort_metrics(shape, flops)
                shape_cache[shape] = flops, intensity, kernel_volume, reduction_size
            flops, intensity, kernel_volume, reduction_size = shape_cache[shape]
        except (TypeError, ValueError, IndexError):
            continue

        preprocessing_us = sum(durations[i] for i in conversions if i < position)
        postprocessing_us = sum(durations[i] for i in conversions if i > position)
        overhead_us = preprocessing_us + postprocessing_us
        records.append(
            {
                "trace": relative_path(path, experiments_dir),
                GROUP_COL: shape,
                BIAS_COL: has_bias,
                KERNEL_COL: kernel,
                DTYPE_COL: row_dtypes[position],
                "flops": flops,
                "duration_with_overhead_us": durations[position] + overhead_us,
                "duration_us": durations[position],
                "preprocessing_us": preprocessing_us,
                "postprocessing_us": postprocessing_us,
                "tflops": flops / (durations[position] + overhead_us) / 1e6,
                INTENSITY_COL: intensity,
                KERNEL_VOLUME_COL: kernel_volume,
                REDUCTION_SIZE_COL: reduction_size,
            }
        )

    return pd.DataFrame.from_records(records), summary


def build_combined_profiler_df(
    paths: list[Path],
    experiments_dir: Path,
    dtypes: tuple[str, ...] = SUPPORTED_DTYPES,
    progress_callback: Callable[[pd.DataFrame], None] | None = None,
    *,
    allow_empty: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    shape_cache: dict[str, tuple[int, float, int, int]] = {}
    dtype_label = dtype_selection_label(dtypes)
    trace_count = len(paths)
    for trace_number, path in enumerate(paths, start=1):
        print(
            f"[{trace_number}/{trace_count}] Processing "
            f"{path.resolve()}",
            flush=True,
        )
        try:
            frame, summary = load_trace(
                path,
                experiments_dir,
                shape_cache,
                dtypes,
            )
        except (OSError, ValueError, pd.errors.ParserError) as error:
            print(f"Skipping {path}: {error}")
            continue
        if frame.empty:
            supported = " or ".join(SUPPORTED_KERNELS)
            print(
                f"Skipping {path}: no qualifying {dtype_label} {supported} rows"
            )
            continue
        frames.append(frame)
        summaries.append(summary)
        if progress_callback is not None:
            progress_callback(pd.concat(frames, ignore_index=True))

    if not frames:
        if allow_empty:
            return pd.DataFrame(columns=[DTYPE_COL]), []
        raise ValueError(
            f"No qualifying {dtype_label} {' or '.join(SUPPORTED_KERNELS)} rows "
            "found in any discovered trace"
        )
    combined = pd.concat(frames, ignore_index=True)

    for summary in summaries:
        rows = combined[combined["trace"] == summary["trace"]]
        conv3d_ops_nn_ms = (
            rows.loc[
                rows[KERNEL_COL] == CONV3D_OPS_NN_KERNEL_NAME,
                "duration_with_overhead_us",
            ].sum()
            / 1e3
        )
        fconv_ms = (
            rows.loc[
                rows[KERNEL_COL] == FCONV_KERNEL_NAME,
                "duration_with_overhead_us",
            ].sum()
            / 1e3
        )
        conv_ms = conv3d_ops_nn_ms + fconv_ms
        total_ms = summary["total_ms"]
        summary.update(
            {
                "conv_ms": conv_ms,
                "conv_%": 100 * conv_ms / total_ms if total_ms else 0.0,
                "conv3d_ops_nn_conv_ms": conv3d_ops_nn_ms,
                "conv3d_ops_nn_conv_%": 100 * conv3d_ops_nn_ms / total_ms if total_ms else 0.0,
                "fconv_ms": fconv_ms,
                "fconv_%": 100 * fconv_ms / total_ms if total_ms else 0.0,
            }
        )
    return combined, summaries


def summaries_for_dtype(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, object]],
    dtype: str,
) -> list[dict[str, object]]:
    """Return per-trace convolution summaries restricted to one dtype."""
    dtype_df = combined_df[combined_df[DTYPE_COL] == dtype]
    trace_names = set(dtype_df["trace"].unique())
    dtype_summaries: list[dict[str, object]] = []

    for original_summary in summaries:
        if original_summary["trace"] not in trace_names:
            continue
        summary = dict(original_summary)
        rows = dtype_df[dtype_df["trace"] == summary["trace"]]
        conv3d_ops_nn_ms = (
            rows.loc[
                rows[KERNEL_COL] == CONV3D_OPS_NN_KERNEL_NAME,
                "duration_with_overhead_us",
            ].sum()
            / 1e3
        )
        fconv_ms = (
            rows.loc[
                rows[KERNEL_COL] == FCONV_KERNEL_NAME,
                "duration_with_overhead_us",
            ].sum()
            / 1e3
        )
        conv_ms = conv3d_ops_nn_ms + fconv_ms
        total_ms = summary["total_ms"]
        summary.update(
            {
                "conv_ms": conv_ms,
                "conv_%": 100 * conv_ms / total_ms if total_ms else 0.0,
                "conv3d_ops_nn_conv_ms": conv3d_ops_nn_ms,
                "conv3d_ops_nn_conv_%": 100 * conv3d_ops_nn_ms / total_ms if total_ms else 0.0,
                "fconv_ms": fconv_ms,
                "fconv_%": 100 * fconv_ms / total_ms if total_ms else 0.0,
            }
        )
        dtype_summaries.append(summary)

    return dtype_summaries


def print_convolution_share(rows: list[dict[str, object]], experiments_dir: Path) -> pd.DataFrame:
    output = pd.DataFrame.from_records(rows)
    total_ms = output["total_ms"].sum()
    aggregate = {
        "trace": "ALL",
        "total_ms": total_ms,
        "conv_ms": output["conv_ms"].sum(),
        "conv_%": 100 * output["conv_ms"].sum() / total_ms if total_ms else 0.0,
        "conv3d_ops_nn_conv_ms": output["conv3d_ops_nn_conv_ms"].sum(),
        "conv3d_ops_nn_conv_%": 100 * output["conv3d_ops_nn_conv_ms"].sum() / total_ms
        if total_ms
        else 0.0,
        "fconv_ms": output["fconv_ms"].sum(),
        "fconv_%": 100 * output["fconv_ms"].sum() / total_ms if total_ms else 0.0,
    }
    output = pd.concat([output, pd.DataFrame([aggregate])], ignore_index=True)
    display = output.copy()
    display["trace"] = display["trace"].map(
        lambda trace: str((experiments_dir / trace).resolve()) if trace != "ALL" else trace
    )
    print(display.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return output


def harmonic_mean(values: pd.Series) -> float:
    """Return the harmonic mean of positive per-occurrence throughput values."""
    samples = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    samples = samples[np.isfinite(samples) & (samples > 0)]
    if len(samples) == 0:
        return float("nan")
    return float(len(samples) / np.reciprocal(samples).sum())


def grouped_throughput(combined_df: pd.DataFrame) -> pd.DataFrame:
    """Return the per-shape throughput values used by the plot."""
    return (
        combined_df.groupby([GROUP_COL, BIAS_COL, KERNEL_COL], sort=False, observed=True)
        .agg(
            tflops=("tflops", harmonic_mean),
            occurrences=("tflops", "size"),
            time_us=("duration_with_overhead_us", "mean"),
        )
        .reset_index()
    )


def shape_performance(
    grouped: pd.DataFrame,
    dtype: str,
    shape_intensities: dict[str, float],
) -> pd.DataFrame:
    """Return the union of conv3d_ops_nn and Fconv shapes and their throughput."""
    throughput = grouped.pivot(
        index=[GROUP_COL, BIAS_COL],
        columns=KERNEL_COL,
        values="tflops",
    ).reindex(columns=SUPPORTED_KERNELS)
    times = grouped.pivot(
        index=[GROUP_COL, BIAS_COL], columns=KERNEL_COL, values="time_us",
    ).reindex(index=throughput.index, columns=SUPPORTED_KERNELS)
    speedup = throughput[FCONV_KERNEL_NAME] / throughput[CONV3D_OPS_NN_KERNEL_NAME]
    speedup = speedup.where(throughput[CONV3D_OPS_NN_KERNEL_NAME] > 0)
    output = pd.DataFrame(
        {
            "dtype": [dtype_display_name(dtype)] * len(throughput),
            "shape": throughput.index.get_level_values(GROUP_COL),
            "has_bias": throughput.index.get_level_values(BIAS_COL),
            "arithmetic_intensity": throughput.index.get_level_values(GROUP_COL).map(shape_intensities),
            "conv3d_ops_nn_tflops": throughput[CONV3D_OPS_NN_KERNEL_NAME].to_numpy(),
            "fconv_tflops": throughput[FCONV_KERNEL_NAME].to_numpy(),
            "speedup": speedup.to_numpy(),
            "conv3d_ops_nn_time_us": times[CONV3D_OPS_NN_KERNEL_NAME].to_numpy(),
            "fconv_time_us": times[FCONV_KERNEL_NAME].to_numpy(),
        }
    )
    return output.sort_values(
        "arithmetic_intensity", ascending=False, kind="stable", ignore_index=True
    )


def write_shapes_snapshot(
    combined_df: pd.DataFrame,
    dtypes: tuple[str, ...],
    base_path: Path,
) -> None:
    """Atomically refresh CSVs only for dtypes with shapes available so far."""
    for dtype in dtypes:
        if combined_df.empty:
            shapes = pd.DataFrame(columns=SHAPE_COLUMNS)
        else:
            dtype_df = combined_df[combined_df[DTYPE_COL] == dtype]
            shapes = (
                trace_shape_performance(dtype_df, dtype)
                if not dtype_df.empty
                else pd.DataFrame(columns=SHAPE_COLUMNS)
            )

        if shapes.empty:
            continue

        output_path = dtype_output_path(base_path, dtype)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(f".{output_path.name}.tmp")
        exported_shapes = shapes.copy()
        if not exported_shapes.empty:
            exported_shapes["shape"] = exported_shapes["shape"].map(csv_shape)
        exported_shapes.to_csv(temporary_path, index=False, na_rep="")
        temporary_path.replace(output_path)


def plot_merged_trace(
    combined_df: pd.DataFrame,
    trace_count: int,
    output_path: Path,
    dtype: str,
) -> None:
    plot_shape_performance(trace_shape_performance(combined_df, dtype), trace_count, output_path, dtype)


def trace_shape_performance(frame: pd.DataFrame, dtype: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=SHAPE_COLUMNS)
    shapes = shape_performance(
        grouped_throughput(frame), dtype,
        frame.groupby(GROUP_COL, sort=False)[INTENSITY_COL].first().to_dict(),
    )
    measurements = ["preprocessing_us", "postprocessing_us"]
    if set(measurements) <= set(frame.columns):
        overhead = (
            frame.loc[frame[KERNEL_COL].eq(CONV3D_OPS_NN_KERNEL_NAME)]
            .groupby([GROUP_COL, BIAS_COL])[measurements].mean()
        )
        overhead.columns = TRACE_OVERHEAD_COLUMNS
        return shapes.join(overhead, on=["shape", "has_bias"])
    return shapes


def plot_shape_performance(
    shapes: pd.DataFrame, trace_count: int | None, output_path: Path, dtype: str,
) -> None:
    intensity_values = shapes["arithmetic_intensity"].to_numpy(dtype=float)
    x_ticks, x_minimum, x_maximum = logarithmic_ticks(intensity_values)
    figure, (axis, speedup_axis) = plt.subplots(
        2,
        1,
        figsize=(24, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1]},
    )

    for kernel, backend in zip(SUPPORTED_KERNELS, ("conv3d_ops_nn", "fconv")):
        throughput = f"{backend}_tflops"
        rows = shapes.loc[shapes[throughput].gt(0)]
        if rows.empty:
            continue
        style = KERNEL_STYLES[kernel]
        axis.scatter(
            rows["arithmetic_intensity"], rows[throughput],
            s=MARKERSIZE * 3, color=style["color"], marker="o",
            alpha=POINT_ALPHA, label=f"{KERNEL_DISPLAY_NAMES[kernel]} ({len(rows)} points)",
            zorder=5,
        )

    axis.set_ylabel("Throughput (TFLOP/s)")
    axis.grid(
        True,
        which="major",
        axis="both",
        linestyle="--",
        linewidth=0.8,
        alpha=0.65,
        color="gray",
    )
    axis.minorticks_off()
    dtype_label = dtype_display_name(dtype)
    title = f"{dtype_label} ops-nn and Fconv"
    if trace_count is not None:
        trace_label = "trace file" if trace_count == 1 else "trace files"
        title += f" across {trace_count} {trace_label}"
    axis.set_title(title)
    peak_mode, peak_tflops = MMAD_PEAKS[dtype]
    axis.axhline(
        peak_tflops,
        color="red",
        linestyle="--",
        linewidth=1.5,
        zorder=4,
    )
    axis.annotate(
        f"{peak_mode} MMAD limit ({peak_tflops:.3f} TFLOP/s)",
        xy=(1, peak_tflops), xycoords=("axes fraction", "data"),
        xytext=(-5, 4), textcoords="offset points", ha="right",
    )
    axis.legend(loc="upper left")

    positive_speedups = shapes.loc[np.isfinite(shapes["speedup"]) & shapes["speedup"].gt(0)]
    if not positive_speedups.empty:
        speedup_axis.scatter(
            positive_speedups["arithmetic_intensity"], positive_speedups["speedup"],
            s=MARKERSIZE * 3, color="blue", marker="o",
            alpha=POINT_ALPHA,
            label=f"Fconv / ops-nn ({len(positive_speedups)} paired points)",
            zorder=5,
        )

    speedup_ticks, speedup_minimum, speedup_maximum = speedup_logarithmic_ticks(
        positive_speedups["speedup"].to_numpy(dtype=float)
    )

    speedup_axis.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Break-even (1x)",
        zorder=4,
    )
    speedup_axis.set_ylabel("Speedup (Fconv / ops-nn)")
    speedup_axis.set_xlabel("Arithmetic intensity (FLOPs / tensor element moved)")
    speedup_axis.set_xscale("log")
    speedup_axis.set_yscale("log")
    speedup_axis.set_xlim(x_minimum, x_maximum)
    speedup_axis.set_ylim(speedup_minimum, speedup_maximum)
    speedup_axis.xaxis.set_major_locator(FixedLocator(x_ticks))
    speedup_axis.xaxis.set_major_formatter(FuncFormatter(format_logarithmic_tick))
    speedup_axis.yaxis.set_major_locator(FixedLocator(speedup_ticks))
    speedup_axis.yaxis.set_major_formatter(FuncFormatter(format_logarithmic_tick))
    speedup_axis.grid(
        True,
        which="major",
        axis="both",
        linestyle="--",
        linewidth=0.8,
        alpha=0.65,
        color="gray",
    )
    speedup_axis.minorticks_off()
    speedup_axis.legend(loc="upper left")
    figure.tight_layout()
    # Use one explicit horizontal layout for the shared GridSpec so neither
    # subplot's label extents can leave it narrower than the other.
    figure.subplots_adjust(left=0.08, right=0.98)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved plot: {output_path}")


def load_sweep_fallbacks(
    directory: Path, dtypes: tuple[str, ...], override: Path | None, disabled: bool,
) -> dict[str, pd.DataFrame]:
    if disabled:
        return {}
    if override is not None:
        sweep = pd.read_csv(override.expanduser())
        return {dtype: sweep for dtype in dtypes if sweep["dtype"].eq(dtype_display_name(dtype)).any()}
    sweeps = {}
    for dtype in dtypes:
        path = dtype_output_path(directory / "fconv_sweep" / "shapes.csv", dtype)
        if path.is_file():
            sweeps[dtype] = pd.read_csv(path)
    return sweeps


def filter_comparison_shapes(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the trace scope to an existing shape or sweep table."""
    settings = [column for column in CONVOLUTION_SETTING_COLUMNS if column in frame]
    if not settings:
        return frame.loc[frame["shape"].map(in_trace_comparison_scope)]
    include = [
        in_trace_comparison_scope(row["shape"], row)
        for row in frame[["shape", *settings]].to_dict("records")
    ]
    return frame.loc[include]


def with_sweep_fallback(traces: pd.DataFrame, sweep: pd.DataFrame, dtype: str) -> pd.DataFrame:
    keys = ["dtype", "shape", "has_bias"]
    intensity = "arithmetic_intensity"
    backends = ("conv3d_ops_nn", "fconv")
    metrics = [f"{backend}_{metric}" for backend in backends for metric in ("tflops", "time_us")]
    frames = []
    for name, source in (("trace", traces), ("sweep", sweep)):
        missing = set(keys + [intensity]) - set(source.columns)
        if missing:
            raise ValueError(f"{name} CSV missing columns: {', '.join(sorted(missing))}")
        source = source.loc[source["dtype"].eq(dtype_display_name(dtype))].copy()
        source["shape"] = source["shape"].map(
            lambda shape: csv_shape(shape) if "(" in shape else " ".join(shape.split())
        )
        source = filter_comparison_shapes(source)
        source["has_bias"] = source["has_bias"].astype(str).str.strip().str.lower()
        if not source["has_bias"].isin(["true", "false"]).all():
            raise ValueError(f"{name} CSV contains an invalid has_bias value")
        source["has_bias"] = source["has_bias"].eq("true")
        source = source.reindex(columns=keys + [intensity] + metrics + list(TRACE_OVERHEAD_COLUMNS))
        for column in [intensity] + metrics:
            values = pd.to_numeric(source[column], errors="coerce")
            source[column] = values.where(np.isfinite(values) & values.gt(0))
        for backend in backends:
            columns = [f"{backend}_tflops", f"{backend}_time_us"]
            source.loc[source[columns].isna().any(axis=1), columns] = np.nan
        frames.append(source.set_index(keys))

    trace, benchmark = frames
    if not trace.index.is_unique:
        raise ValueError("Trace CSV must contain one aggregate per dtype, shape, and bias")
    averaged = benchmark.groupby(level=keys, sort=False).mean()
    result = trace.combine_first(averaged)
    for backend in backends:
        timing = f"{backend}_time_us"
        from_trace = trace[timing].reindex(result.index).notna()
        result[f"{backend}_source"] = np.where(
            from_trace, "trace", np.where(result[timing].notna(), "sweep", "")
        )
    for column in TRACE_OVERHEAD_COLUMNS:
        values = trace[column].reindex(result.index)
        result[column] = values.where(result["conv3d_ops_nn_source"].eq("trace"))
    result["speedup"] = result["fconv_tflops"] / result["conv3d_ops_nn_tflops"]
    result = result.dropna(subset=[f"{backend}_time_us" for backend in backends], how="all")
    return result.reset_index().sort_values(intensity, ascending=False, ignore_index=True)


def save_fallback_analysis(
    traces: pd.DataFrame, sweep: pd.DataFrame, dtype: str, trace_count: int | None,
    output_base: Path, shapes_base: Path | None,
) -> None:
    shapes = with_sweep_fallback(traces, sweep, dtype)
    if shapes.empty:
        return
    plot_shape_performance(shapes, trace_count, dtype_output_path(output_base, dtype), dtype)
    if shapes_base is None:
        return
    path = dtype_output_path(shapes_base, dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    shapes.to_csv(temporary, index=False, na_rep="")
    temporary.replace(path)
    print(f"Saved shapes: {path}")


def main() -> int:
    args = parse_args()
    try:
        queries = parse_queries(args.query)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    dtypes = selected_dtypes(args.dtype)
    if args.trace_shapes_csv:
        fallback_dir = args.trace_shapes_csv.expanduser().resolve().parent
    else:
        try:
            experiments_dir = (args.fconv_experiments_dir or default_experiments_dir()).expanduser().resolve()
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        fallback_dir = results_dir(experiments_dir)
    plot_base = args.output or fallback_dir / "trace_analysis.png"
    fallback_shapes = args.shapes_csv if isinstance(args.shapes_csv, Path) else None
    try:
        sweeps = load_sweep_fallbacks(fallback_dir, dtypes, args.sweep_fallback, args.no_sweep_fallback)
        if args.trace_shapes_csv:
            traces = pd.read_csv(args.trace_shapes_csv.expanduser())
            traces = filter_comparison_shapes(traces)
            for dtype in dtypes:
                shapes = traces.loc[traces["dtype"].eq(dtype_display_name(dtype))]
                if dtype in sweeps:
                    save_fallback_analysis(shapes, sweeps[dtype], dtype, None, plot_base, fallback_shapes)
                elif not shapes.empty:
                    plot_shape_performance(shapes, None, dtype_output_path(plot_base, dtype), dtype)
            plt.close("all")
            return 0
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 2

    try:
        roots = analysis_roots(experiments_dir, args.conv3d_ops_nn_experiments_dir)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    output_base_path = (
        args.output.expanduser().resolve()
        if args.output
        else results_dir(experiments_dir) / "trace_analysis.png"
    )
    if args.shapes_csv is True or sweeps:
        shapes_base_path = results_dir(experiments_dir) / "shapes.csv"
    else:
        shapes_base_path = (
            args.shapes_csv.expanduser().resolve() if args.shapes_csv else None
        )
    if shapes_base_path is not None:
        progress_callback = lambda current_df: write_shapes_snapshot(
            current_df, dtypes, shapes_base_path
        )
    else:
        progress_callback = None

    paths = discover_files(
        roots,
        "op_summary*.csv",
        limit_per_root=args.limit,
        include=lambda path: artifact_matches_queries(path, queries),
    )
    if not paths:
        query_label = (
            " matching " + ", ".join(f"{key}={value}" for key, value in queries)
            if queries else ""
        )
        print(f"No op_summary*.csv files{query_label} found in {roots}", file=sys.stderr)
        return 2
    if queries:
        print("Query: " + ", ".join(f"{key}={value}" for key, value in queries))
    limit_label = f" (limited to {args.limit} per directory)" if args.limit is not None else ""
    print(f"Discovered {len(paths)} op_summary file(s) in {', '.join(map(str, roots))}{limit_label}")
    for path in paths:
        print(f"  {path.resolve()}")

    try:
        combined_df, all_summary_rows = build_combined_profiler_df(
            paths,
            experiments_dir,
            dtypes,
            progress_callback=progress_callback,
            allow_empty=bool(sweeps),
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    if shapes_base_path is not None:
        write_shapes_snapshot(
            combined_df, dtypes, shapes_base_path
        )
    summary_base_path = (
        results_dir(experiments_dir) / "convolution_share.csv"
    )

    for dtype in dtypes:
        dtype_df = combined_df[combined_df[DTYPE_COL] == dtype]
        if dtype in sweeps:
            trace_count = dtype_df["trace"].nunique() if not dtype_df.empty else 0
            try:
                save_fallback_analysis(
                    trace_shape_performance(dtype_df, dtype), sweeps[dtype], dtype,
                    trace_count, plot_base, fallback_shapes,
                )
            except (OSError, ValueError) as error:
                print(error, file=sys.stderr)
                return 2
        if dtype_df.empty:
            print(
                f"Skipping {dtype_display_name(dtype)}: no qualifying "
                f"{' or '.join(SUPPORTED_KERNELS)} rows"
            )
            continue

        trace_names = set(dtype_df["trace"].unique())
        summary_rows = summaries_for_dtype(combined_df, all_summary_rows, dtype)
        summary = print_convolution_share(summary_rows, experiments_dir)
        summary_path = dtype_output_path(summary_base_path, dtype)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False)
        print(f"Saved summary: {summary_path}")

        output_path = dtype_output_path(output_base_path, dtype)
        if dtype not in sweeps:
            plot_merged_trace(dtype_df, len(trace_names), output_path, dtype)

        if shapes_base_path is not None:
            shapes_path = dtype_output_path(
                shapes_base_path, dtype
            )
            print(f"Saved shapes: {shapes_path}")
    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
