#!/usr/bin/env python3

import argparse
import re
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing analysis dependency: {error.name}. "
        "Install numpy, pandas, and matplotlib before running this script."
    ) from error


MARKERSIZE = 8
NATIVE_KERNEL_NAME = "Conv3DV2"
FCONV_KERNEL_NAME = "Fconv"
SUPPORTED_KERNELS = (NATIVE_KERNEL_NAME, FCONV_KERNEL_NAME)
KERNEL_STYLES = {
    NATIVE_KERNEL_NAME: {"color": "red", "marker": "o"},
    FCONV_KERNEL_NAME: {"color": "green", "marker": "^"},
}
GROUP_COL = "Joined Shapes"
KERNEL_COL = "Kernel"
INTENSITY_COL = "Arithmetic Intensity"
KERNEL_VOLUME_COL = "Kernel Volume"
REDUCTION_SIZE_COL = "Reduction Size"
TRACE_COL = "Trace"
RUN_COL = "Run"
TRACE_NATIVE_CONV_US_COL = "Trace Native Convolution Time (us)"
TRACE_HAS_FCONV_COL = "Trace Has Fconv"
IMPORTANCE_COL = "Mean Native Convolution Share (%)"
RUN_DIRECTORY_RE = re.compile(r"\d{8}_\d{6}_\d{6}Z")
CSV_COLUMNS = {
    "Task Duration(us)",
    "Duration(us)",
    "Op Name",
    "Name",
    "OP Type",
    "Type",
    "Input Formats",
    "Input Shapes",
    "Output Shapes",
}


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Analyse every msprof op_summary CSV below a results directory."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=repo_dir / "results",
        help="Directory searched recursively for op_summary*.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Plot path (default: <results-dir>/trace_analysis.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the plot interactively after saving it.",
    )
    return parser.parse_args()


def discover_trace_paths(results_dir: Path) -> list[Path]:
    """Return every exported msprof op_summary CSV below results_dir."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    paths = sorted(path for path in results_dir.rglob("op_summary*.csv") if path.is_file())
    if not paths:
        raise FileNotFoundError(
            f"No op_summary*.csv files found below {results_dir}. "
            "Check that the runs used --msprof and that msprof exported its CSV output."
        )
    return paths


def run_identifier(path: Path, results_dir: Path) -> str:
    """Return the timestamped inference-run directory containing a trace."""
    for parent in path.parents:
        if RUN_DIRECTORY_RE.fullmatch(parent.name):
            return str(parent.relative_to(results_dir))
        if parent == results_dir:
            break
    return str(path.relative_to(results_dir))


def integer(values) -> list[int]:
    return [int(x.strip()) for x in values]


def prod(values) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def clean_shape_string(value) -> str:
    return str(value).strip().strip('()"')


def shapesconv2flops(input_shapes, output_shapes) -> int:
    input_shapes = clean_shape_string(input_shapes)
    output_shapes = clean_shape_string(output_shapes)
    filter_shapes = integer(input_shapes.split(";")[1].split(","))
    output_shapes_values = integer(output_shapes.split(","))
    return 2 * filter_shapes[0] * filter_shapes[3] * prod(output_shapes_values)


def direct_conv_flops(input_shapes, output_shapes) -> int:
    """Calculate FLOPs for direct NCDHW and OIDHW profiler shapes."""
    input_parts = clean_shape_string(input_shapes).split(";")
    if len(input_parts) != 2:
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


def shape2fullshape(input_shape_str, output_shape_str) -> str:
    input_shape = integer(clean_shape_string(input_shape_str).replace(";", ",").split(","))
    output_shape = integer(clean_shape_string(output_shape_str).split(","))

    cin = input_shape[2] * input_shape[5]
    din, hin, win = input_shape[1], input_shape[3], input_shape[4]
    cout = input_shape[7] * input_shape[8]
    dout, hout, wout = output_shape[1], output_shape[3], output_shape[4]
    kd, kh, kw = din - dout + 1, hin - hout + 1, win - wout + 1

    inputs = ",".join(str(x) for x in [1, cin, din, hin, win])
    weights = ",".join(str(x) for x in [cout, cin, kd, kh, kw])
    output = ",".join(str(x) for x in [1, cout, dout, hout, wout])
    return f"({inputs}) ({weights}) -> ({output})"


def canonical_shape(input_shape_str, output_shape_str) -> str:
    """Convert blocked profiler shapes to a readable NCDHW representation."""
    input_shape_str = clean_shape_string(input_shape_str)
    output_shape_str = clean_shape_string(output_shape_str)
    input_parts = [clean_shape_string(part) for part in input_shape_str.split(";")]

    if len(input_parts) == 2:
        inputs = integer(input_parts[0].split(","))
        weights = integer(input_parts[1].split(","))
        output = integer(output_shape_str.split(","))
        if len(inputs) != 5 or len(weights) != 5 or len(output) != 5:
            raise ValueError(f"Invalid direct convolution shape: {input_shape_str}")
        return (
            f"({','.join(map(str, inputs))}) "
            f"({','.join(map(str, weights))}) -> "
            f"({','.join(map(str, output))})"
        )

    return shape2fullshape(input_shape_str, output_shape_str)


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


def required_column(df: pd.DataFrame, alternatives: tuple[str, ...], path: Path) -> str:
    for column in alternatives:
        if column in df.columns:
            return column
    raise ValueError(f"{path} is missing one of these columns: {alternatives}")


def trace_columns(df: pd.DataFrame, path: Path) -> tuple[str, str, str]:
    duration_col = required_column(df, ("Task Duration(us)", "Duration(us)"), path)
    name_col = required_column(df, ("Op Name", "Name"), path)
    type_col = required_column(df, ("OP Type", "Type"), path)
    required = {"Input Formats", "Input Shapes", "Output Shapes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return duration_col, name_col, type_col


def kernel_masks(
    df: pd.DataFrame, type_col: str, name_col: str
) -> tuple[np.ndarray, np.ndarray]:
    op_types = df[type_col].astype(str).str.strip().str.casefold()
    op_names = df[name_col].astype(str).str.strip().str.casefold()
    native_name = NATIVE_KERNEL_NAME.casefold()
    fconv_name = FCONV_KERNEL_NAME.casefold()
    is_native = ((op_types == native_name) | (op_names == native_name)).to_numpy()
    is_fconv = ((op_types == fconv_name) | (op_names == fconv_name)).to_numpy()
    return is_native, is_fconv


def native_layout_overhead_positions(
    is_native: np.ndarray, is_layout_overhead: np.ndarray
) -> set[int]:
    """Return layout-overhead rows belonging to native convolutions.

    A native convolution may have up to three layout conversions immediately before
    it and one immediately after it.  Rows in those slots only count as overhead
    when their composite profiler name contains ``TransData``; this includes the
    associated ``MemSet`` operation.
    """
    positions: set[int] = set()
    for position in np.flatnonzero(is_native):
        for neighbour in (position - 3, position - 2, position - 1, position + 1):
            if (
                0 <= neighbour < len(is_layout_overhead)
                and is_layout_overhead[neighbour]
            ):
                positions.add(neighbour)
    return positions


def summarize_trace(
    path: Path,
    results_dir: Path,
    durations: np.ndarray,
    is_native: np.ndarray,
    is_fconv: np.ndarray,
    is_layout_overhead: np.ndarray,
) -> dict[str, object]:
    total_us = durations.sum()
    overhead_positions = native_layout_overhead_positions(
        is_native, is_layout_overhead
    )
    overhead_us = (
        durations[list(overhead_positions)].sum() if overhead_positions else 0.0
    )
    native_conv_us = durations[is_native].sum() + overhead_us
    fconv_us = durations[is_fconv].sum()
    conv_us = native_conv_us + fconv_us

    return {
        "trace": str(path.relative_to(results_dir)),
        "total_ms": total_us / 1e3,
        "conv_ms": conv_us / 1e3,
        "conv_%": 100 * conv_us / total_us if total_us else 0.0,
        "native_conv_ms": native_conv_us / 1e3,
        "native_conv_%": 100 * native_conv_us / total_us if total_us else 0.0,
        "fconv_ms": fconv_us / 1e3,
        "fconv_%": 100 * fconv_us / total_us if total_us else 0.0,
    }


def load_trace(
    path: Path,
    results_dir: Path,
    shape_cache: dict[tuple[str, str, str], tuple[int, str]],
) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(path, usecols=lambda column: column in CSV_COLUMNS).reset_index(
        drop=True
    )
    duration_col, name_col, type_col = trace_columns(df, path)
    durations = pd.to_numeric(df[duration_col], errors="coerce").fillna(0).to_numpy()
    is_native, is_fconv = kernel_masks(df, type_col, name_col)
    op_names = df[name_col].astype(str).str.strip().str.casefold()
    is_layout_overhead = op_names.str.contains(
        "TransData".casefold(), regex=False, na=False
    ).to_numpy()
    summary = summarize_trace(
        path, results_dir, durations, is_native, is_fconv, is_layout_overhead
    )

    formats = df["Input Formats"].astype(str).str.strip().to_numpy()
    valid_native = is_native & (formats == "NDC1HWC0:1;FRACTAL_Z_3D:1;ND")
    valid_fconv = is_fconv & (formats == "ND;ND")
    positions = np.flatnonzero((valid_native | valid_fconv) & (durations > 0))
    input_shapes = df["Input Shapes"].to_numpy()
    output_shapes = df["Output Shapes"].to_numpy()
    trace = str(path.relative_to(results_dir))
    run = run_identifier(path, results_dir)
    trace_native_conv_us = float(summary["native_conv_ms"]) * 1e3
    trace_has_fconv = bool(is_fconv.any())
    records: list[dict[str, object]] = []

    for position in positions:
        kernel = FCONV_KERNEL_NAME if valid_fconv[position] else NATIVE_KERNEL_NAME
        input_shape = input_shapes[position]
        output_shape = output_shapes[position]
        cache_key = (kernel, str(input_shape), str(output_shape))
        try:
            if cache_key not in shape_cache:
                flops = (
                    direct_conv_flops(input_shape, output_shape)
                    if kernel == FCONV_KERNEL_NAME
                    else shapesconv2flops(input_shape, output_shape)
                )
                shape_cache[cache_key] = (
                    flops,
                    canonical_shape(input_shape, output_shape),
                )
            flops, shape = shape_cache[cache_key]
            intensity, kernel_volume, reduction_size = shape_sort_metrics(
                shape, flops
            )
        except (TypeError, ValueError, IndexError):
            continue

        overhead_us = 0.0
        if kernel == NATIVE_KERNEL_NAME:
            neighbours = (position - 3, position - 2, position - 1, position + 1)
            overhead_us = sum(
                durations[neighbour]
                for neighbour in neighbours
                if 0 <= neighbour < len(df) and is_layout_overhead[neighbour]
            )
        records.append(
            {
                TRACE_COL: trace,
                RUN_COL: run,
                TRACE_NATIVE_CONV_US_COL: trace_native_conv_us,
                TRACE_HAS_FCONV_COL: trace_has_fconv,
                GROUP_COL: shape,
                KERNEL_COL: kernel,
                "flops": flops,
                "duration_with_overhead_us": durations[position] + overhead_us,
                "duration_us": durations[position],
                "tflops": flops / (durations[position] + overhead_us) / 1e6,
                INTENSITY_COL: intensity,
                KERNEL_VOLUME_COL: kernel_volume,
                REDUCTION_SIZE_COL: reduction_size,
            }
        )

    return pd.DataFrame.from_records(records), summary


def build_combined_profiler_df(
    paths: list[Path], results_dir: Path
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    shape_cache: dict[tuple[str, str, str], tuple[int, str]] = {}
    for path in paths:
        try:
            frame, summary = load_trace(path, results_dir, shape_cache)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            print(f"Skipping {path}: {error}")
            continue
        if frame.empty:
            supported = " or ".join(SUPPORTED_KERNELS)
            print(f"Skipping {path}: no qualifying {supported} rows")
            continue
        frames.append(frame)
        summaries.append(summary)

    if not frames:
        raise ValueError(
            f"No qualifying {' or '.join(SUPPORTED_KERNELS)} rows found in any "
            "discovered trace"
        )
    return pd.concat(frames, ignore_index=True), summaries


def print_convolution_share(rows: list[dict[str, object]]) -> pd.DataFrame:
    output = pd.DataFrame.from_records(rows)
    total_ms = output["total_ms"].sum()
    aggregate = {
        "trace": "ALL",
        "total_ms": total_ms,
        "conv_ms": output["conv_ms"].sum(),
        "conv_%": 100 * output["conv_ms"].sum() / total_ms if total_ms else 0.0,
        "native_conv_ms": output["native_conv_ms"].sum(),
        "native_conv_%": 100 * output["native_conv_ms"].sum() / total_ms
        if total_ms
        else 0.0,
        "fconv_ms": output["fconv_ms"].sum(),
        "fconv_%": 100 * output["fconv_ms"].sum() / total_ms if total_ms else 0.0,
    }
    output = pd.concat([output, pd.DataFrame([aggregate])], ignore_index=True)
    print(output.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return output


def calculate_shape_importance(combined_df: pd.DataFrame) -> pd.Series:
    """Average each shape's native-convolution time share across containing runs."""
    trace_metadata = combined_df[
        [RUN_COL, TRACE_COL, TRACE_NATIVE_CONV_US_COL, TRACE_HAS_FCONV_COL]
    ].drop_duplicates(subset=[TRACE_COL])
    run_metadata = trace_metadata.groupby(RUN_COL, sort=False).agg(
        native_conv_us=(TRACE_NATIVE_CONV_US_COL, "sum"),
        has_fconv=(TRACE_HAS_FCONV_COL, "any"),
    )
    standard_runs = run_metadata.index[~run_metadata["has_fconv"]]
    native_rows = combined_df[
        (combined_df[KERNEL_COL] == NATIVE_KERNEL_NAME)
        & combined_df[RUN_COL].isin(standard_runs)
    ]
    if native_rows.empty:
        return pd.Series(dtype=float, name=IMPORTANCE_COL)

    shape_time_per_run = (
        native_rows.groupby([RUN_COL, GROUP_COL], sort=False, observed=True)[
            "duration_with_overhead_us"
        ]
        .sum()
        .rename("shape_us")
        .reset_index()
    )
    shape_time_per_run = shape_time_per_run.join(
        run_metadata["native_conv_us"], on=RUN_COL
    )
    shape_time_per_run = shape_time_per_run[
        shape_time_per_run["native_conv_us"] > 0
    ]
    shape_time_per_run["share"] = (
        100
        * shape_time_per_run["shape_us"]
        / shape_time_per_run["native_conv_us"]
    )
    return (
        shape_time_per_run.groupby(GROUP_COL, sort=False, observed=True)["share"]
        .mean()
        .rename(IMPORTANCE_COL)
    )


def plot_merged_trace(combined_df: pd.DataFrame, trace_count: int, output_path: Path) -> None:
    grouped = (
        combined_df.groupby([GROUP_COL, KERNEL_COL], sort=False, observed=True)
        .agg(
            {
                "flops": "sum",
                "duration_with_overhead_us": "sum",
                "duration_us": "sum",
            }
        )
        .reset_index()
    )
    grouped["tflops"] = (
        grouped["flops"] / grouped["duration_with_overhead_us"] / 1e6
    )
    importance = calculate_shape_importance(combined_df)
    if importance.empty:
        print(
            "Warning: no standard/native runs were available for shape importance"
        )
    shape_order = (
        combined_df.groupby(GROUP_COL, sort=False)
        .agg(
            {
                INTENSITY_COL: "first",
                KERNEL_VOLUME_COL: "first",
                REDUCTION_SIZE_COL: "first",
                "flops": "first",
            }
        )
        .join(importance)
    )
    shape_order[IMPORTANCE_COL] = shape_order[IMPORTANCE_COL].fillna(0.0)
    sorted_shapes = (
        shape_order.sort_values(
            [
                INTENSITY_COL,
                KERNEL_VOLUME_COL,
                REDUCTION_SIZE_COL,
                "flops",
            ],
            kind="stable",
        )
        .index.tolist()
    )
    shape_intensities = shape_order[INTENSITY_COL].to_dict()
    figure, (axis, speedup_axis) = plt.subplots(
        2,
        1,
        figsize=(30, 14),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    for kernel in SUPPORTED_KERNELS:
        rows = grouped[grouped[KERNEL_COL] == kernel]
        if rows.empty:
            continue
        style = KERNEL_STYLES[kernel]
        label = (
            "Fconv: TFLOP/s (direct ND layout)"
            if kernel == FCONV_KERNEL_NAME
            else "Conv3DV2: TFLOP/s (with layout overhead)"
        )
        axis.scatter(
            rows[GROUP_COL].map(shape_intensities),
            rows["tflops"],
            s=MARKERSIZE * 3,
            color=style["color"],
            marker=style["marker"],
            label=label,
            zorder=5,
        )

    importance_axis = axis.twinx()
    importance_values = importance.reindex(sorted_shapes, fill_value=0.0)
    intensity_values = np.array(
        [shape_intensities[shape] for shape in sorted_shapes], dtype=float
    )
    unique_intensities = np.unique(intensity_values)
    if len(unique_intensities) > 1:
        bar_width = 0.65 * np.min(np.diff(unique_intensities))
    else:
        bar_width = max(abs(unique_intensities[0]) * 0.05, 0.1)
    importance_axis.bar(
        intensity_values,
        importance_values,
        alpha=0.18,
        color="steelblue",
        width=bar_width,
        zorder=0,
    )
    importance_axis.set_ylabel(IMPORTANCE_COL)

    axis.set_zorder(importance_axis.get_zorder() + 1)
    axis.patch.set_visible(False)
    axis.grid(
        True,
        which="major",
        axis="both",
        linestyle=":",
        linewidth=0.5,
        alpha=0.4,
        color="gray",
    )
    axis.minorticks_off()
    axis.set_title("Conv3DV2 (red circles) vs Fconv (green triangles)")
    axis.legend(markerscale=4)

    throughput_by_kernel = grouped.pivot(
        index=GROUP_COL,
        columns=KERNEL_COL,
        values="tflops",
    )
    if all(kernel in throughput_by_kernel.columns for kernel in SUPPORTED_KERNELS):
        paired = throughput_by_kernel.dropna(subset=list(SUPPORTED_KERNELS))
        paired = paired[paired[NATIVE_KERNEL_NAME] > 0].copy()
        paired["speedup"] = (
            paired[FCONV_KERNEL_NAME] / paired[NATIVE_KERNEL_NAME]
        )
        speedup_axis.scatter(
            paired.index.map(shape_intensities),
            paired["speedup"],
            s=MARKERSIZE * 3,
            color="blue",
            marker="o",
            label="Fconv / Conv3DV2",
            zorder=5,
        )

    speedup_axis.axhline(
        1.0,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label="Break-even (1x)",
        zorder=4,
    )
    speedup_axis.set_ylabel("Speedup (Fconv / Conv3DV2)")
    speedup_axis.set_xlabel(
        "Arithmetic intensity "
        f"(one point per shape; unique across {trace_count} trace file(s))"
    )
    speedup_axis.margins(x=0.03)
    speedup_axis.grid(
        True,
        which="major",
        axis="both",
        linestyle=":",
        linewidth=0.5,
        alpha=0.4,
        color="gray",
    )
    speedup_axis.minorticks_off()
    speedup_axis.legend()
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved plot: {output_path}")


def main() -> int:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else results_dir / "trace_analysis.png"
    )

    paths = discover_trace_paths(results_dir)
    print(f"Discovered {len(paths)} op_summary file(s) below {results_dir}")
    for path in paths:
        print(f"  {path.relative_to(results_dir)}")

    combined_df, summary_rows = build_combined_profiler_df(paths, results_dir)
    summary = print_convolution_share(summary_rows)
    summary_path = results_dir / "convolution_share.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    plot_merged_trace(combined_df, len(summary_rows), output_path)
    if args.show:
        plt.show()
    else:
        plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
