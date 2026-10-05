#!/usr/bin/env python3

import argparse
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


PEAK_PERFORMANCE_TFLOPS = 280
MARKERSIZE = 14
PRETTY_NAMES = {
    "tflops": "TFLOP/s (only convolution) - profiler",
    "tflops_with_layout_overhead": "TFLOP/s (with layout overhead) - profiler",
}
COLS = ["tflops_with_layout_overhead"]
PROFILER_ACCUMULATE_COLS = {
    "tflops": "duration_us",
    "tflops_with_layout_overhead": "duration_with_overhead_us",
}
SORT_BY = "tflops_with_layout_overhead"
NATIVE_KERNEL_NAME = "Conv3DV2"
FCONV_KERNEL_NAME = "Fconv"
SUPPORTED_KERNELS = (NATIVE_KERNEL_NAME, FCONV_KERNEL_NAME)
KERNEL_STYLES = {
    NATIVE_KERNEL_NAME: {"color": "red", "marker": "o"},
    FCONV_KERNEL_NAME: {"color": "green", "marker": "D"},
}
GROUP_COL = "Joined Shapes"
KERNEL_COL = "Kernel"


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


def kernel_name(op_type, op_name) -> str | None:
    """Return the supported kernel represented by a profiler row."""
    normalized_type = str(op_type).strip().casefold()
    normalized_name = str(op_name).strip().casefold()
    if FCONV_KERNEL_NAME.casefold() in (normalized_type, normalized_name):
        return FCONV_KERNEL_NAME
    if NATIVE_KERNEL_NAME.casefold() in (normalized_type, normalized_name):
        return NATIVE_KERNEL_NAME
    return None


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


def required_column(df: pd.DataFrame, alternatives: tuple[str, ...], path: Path) -> str:
    for column in alternatives:
        if column in df.columns:
            return column
    raise ValueError(f"{path} is missing one of these columns: {alternatives}")


def add_tflops(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Add convolution TFLOP/s and layout-overhead columns."""
    df = df.copy().reset_index(drop=True)
    duration_col = required_column(df, ("Task Duration(us)", "Duration(us)"), path)
    name_col = required_column(df, ("Op Name", "Name"), path)
    type_col = required_column(df, ("OP Type", "Type"), path)
    required = {"Input Formats", "Input Shapes", "Output Shapes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    for column in (
        "tflops",
        "tflops_utilization(%)",
        "tflops_with_layout_overhead",
        "flops",
        "duration_us",
        "duration_with_overhead_us",
    ):
        df[column] = np.nan
    df[KERNEL_COL] = None

    for position, row in df.iterrows():
        kernel = kernel_name(row[type_col], row[name_col])
        input_formats = str(row["Input Formats"]).strip()
        is_native = (
            kernel == NATIVE_KERNEL_NAME
            and input_formats == "NDC1HWC0:1;FRACTAL_Z_3D:1;ND"
        )
        is_fconv = kernel == FCONV_KERNEL_NAME and input_formats == "ND;ND"
        if not (is_native or is_fconv):
            continue

        try:
            flops = (
                direct_conv_flops(row["Input Shapes"], row["Output Shapes"])
                if is_fconv
                else shapesconv2flops(row["Input Shapes"], row["Output Shapes"])
            )
            duration_us = float(row[duration_col])
        except (TypeError, ValueError, IndexError):
            continue
        if duration_us <= 0:
            continue

        overhead_us = 0.0
        if is_native:
            neighbour_positions = [
                pos
                for pos in (position - 3, position - 2, position - 1, position + 1)
                if 0 <= pos < len(df)
            ]
            neighbours = df.iloc[neighbour_positions]
            layout_rows = neighbours[
                neighbours[name_col]
                .astype(str)
                .str.contains("trans", case=False, na=False)
            ]
            overhead_us = pd.to_numeric(
                layout_rows[duration_col], errors="coerce"
            ).sum()
        duration_with_overhead_us = duration_us + overhead_us
        tflops = flops / (duration_us / 1e6) / 1e12

        df.at[position, "tflops"] = tflops
        df.at[position, "tflops_utilization(%)"] = (
            tflops / PEAK_PERFORMANCE_TFLOPS * 100
        )
        df.at[position, "tflops_with_layout_overhead"] = (
            flops / (duration_with_overhead_us / 1e6) / 1e12
        )
        df.at[position, "flops"] = flops
        df.at[position, "duration_us"] = duration_us
        df.at[position, "duration_with_overhead_us"] = duration_with_overhead_us
        df.at[position, KERNEL_COL] = kernel

    df["__duration_us__"] = pd.to_numeric(df[duration_col], errors="coerce")
    df["__op_type__"] = df[type_col]
    return df


def load_and_process_profiler_trace(path: Path) -> pd.DataFrame:
    df = add_tflops(pd.read_csv(path), path)
    df = df[df[KERNEL_COL].isin(SUPPORTED_KERNELS)].copy()
    df = df[df["tflops_with_layout_overhead"].notna()].copy()
    if df.empty:
        return df

    shapes: list[str] = []
    keep: list[bool] = []
    for input_shape, output_shape in zip(df["Input Shapes"], df["Output Shapes"]):
        try:
            shapes.append(canonical_shape(input_shape, output_shape))
            keep.append(True)
        except (TypeError, ValueError, IndexError):
            keep.append(False)
    df = df[keep].copy()
    df[GROUP_COL] = shapes
    df["__source_path__"] = str(path)
    return df


def build_combined_profiler_df(paths: list[Path]) -> tuple[pd.DataFrame, list[Path]]:
    frames: list[pd.DataFrame] = []
    used_paths: list[Path] = []
    for path in paths:
        try:
            frame = load_and_process_profiler_trace(path)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            print(f"Skipping {path}: {error}")
            continue
        if frame.empty:
            supported = " or ".join(SUPPORTED_KERNELS)
            print(f"Skipping {path}: no qualifying {supported} rows")
            continue
        frames.append(frame)
        used_paths.append(path)

    if not frames:
        raise ValueError(
            f"No qualifying {' or '.join(SUPPORTED_KERNELS)} rows found in any "
            "discovered trace"
        )
    return pd.concat(frames, ignore_index=True), used_paths


def get_sorted_shapes(df: pd.DataFrame, stat: str) -> list[str]:
    means = df.groupby(GROUP_COL, sort=False)[stat].mean().sort_values()
    return means.index.tolist()


def convolution_share(path: Path, results_dir: Path) -> dict[str, object]:
    df = pd.read_csv(path).reset_index(drop=True)
    duration_col = required_column(df, ("Task Duration(us)", "Duration(us)"), path)
    type_col = required_column(df, ("OP Type", "Type"), path)
    name_col = required_column(df, ("Op Name", "Name"), path)
    durations = pd.to_numeric(df[duration_col], errors="coerce").fillna(0).to_numpy()
    total_us = durations.sum()

    kernels = np.array([
        kernel_name(op_type, op_name)
        for op_type, op_name in zip(df[type_col], df[name_col])
    ])
    is_native = kernels == NATIVE_KERNEL_NAME
    is_fconv = kernels == FCONV_KERNEL_NAME
    is_conv = is_native | is_fconv
    is_trans = (
        df[name_col]
        .astype(str)
        .str.contains("trans", case=False, na=False)
        .to_numpy()
    )
    conv_us = durations[is_conv].sum()
    native_conv_us = durations[is_native].sum()
    fconv_us = durations[is_fconv].sum()

    trans_positions: set[int] = set()
    for position in np.flatnonzero(is_native):
        for neighbour in (position - 3, position - 2, position - 1, position + 1):
            if (
                0 <= neighbour < len(df)
                and not is_conv[neighbour]
                and is_trans[neighbour]
            ):
                trans_positions.add(neighbour)
    trans_us = durations[sorted(trans_positions)].sum() if trans_positions else 0.0

    relative_path = path.relative_to(results_dir)
    return {
        "trace": str(relative_path),
        "total_ms": total_us / 1e3,
        "conv_ms": conv_us / 1e3,
        "conv_%": 100 * conv_us / total_us if total_us else 0.0,
        "native_conv_ms": native_conv_us / 1e3,
        "native_conv_%": 100 * native_conv_us / total_us if total_us else 0.0,
        "fconv_ms": fconv_us / 1e3,
        "fconv_%": 100 * fconv_us / total_us if total_us else 0.0,
        "trans_%": 100 * trans_us / total_us if total_us else 0.0,
        "conv+trans_%": 100 * (conv_us + trans_us) / total_us if total_us else 0.0,
    }


def print_convolution_share(paths: list[Path], results_dir: Path) -> pd.DataFrame:
    rows = [convolution_share(path, results_dir) for path in paths]
    output = pd.DataFrame(rows)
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
        "trans_%": (output["trans_%"] * output["total_ms"]).sum() / total_ms
        if total_ms
        else 0.0,
        "conv+trans_%": (
            (output["conv+trans_%"] * output["total_ms"]).sum() / total_ms
            if total_ms
            else 0.0
        ),
    }
    output = pd.concat([output, pd.DataFrame([aggregate])], ignore_index=True)
    print(output.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return output


def plot_merged_trace(combined_df: pd.DataFrame, trace_count: int, output_path: Path) -> None:
    sorted_shapes = get_sorted_shapes(combined_df, SORT_BY)
    figure, axis = plt.subplots(figsize=(30, 10))

    for column in COLS:
        duration_field = PROFILER_ACCUMULATE_COLS[column]
        for kernel in SUPPORTED_KERNELS:
            positions: list[int] = []
            values: list[float] = []
            for position, shape in enumerate(sorted_shapes):
                rows = combined_df[
                    (combined_df[GROUP_COL] == shape)
                    & (combined_df[KERNEL_COL] == kernel)
                ]
                if rows.empty:
                    continue
                total_flops = rows["flops"].sum()
                total_duration_us = rows[duration_field].sum()
                positions.append(position)
                values.append(total_flops / (total_duration_us / 1e6) / 1e12)
            if not values:
                continue
            style = KERNEL_STYLES[kernel]
            axis.scatter(
                positions,
                values,
                s=MARKERSIZE * 3,
                color=style["color"],
                marker=style["marker"],
                label=f"{kernel}: {PRETTY_NAMES.get(column, column)}",
                zorder=5,
            )

    time_axis = axis.twinx()
    bar_width = 0.32
    for index, kernel in enumerate(SUPPORTED_KERNELS):
        accumulated_seconds = [
            combined_df.loc[
                (combined_df[GROUP_COL] == shape)
                & (combined_df[KERNEL_COL] == kernel),
                "__duration_us__",
            ].sum()
            / 1e6
            for shape in sorted_shapes
        ]
        offset = (index - (len(SUPPORTED_KERNELS) - 1) / 2) * bar_width
        time_axis.bar(
            np.arange(len(sorted_shapes)) + offset,
            accumulated_seconds,
            alpha=0.15,
            color=KERNEL_STYLES[kernel]["color"],
            width=bar_width,
            zorder=0,
        )
    time_axis.set_ylabel("Time (s) - accumulated across all traces")

    axis.set_zorder(time_axis.get_zorder() + 1)
    axis.patch.set_visible(False)
    axis.set_xlabel(
        "Input shapes for Conv3DV2 and Fconv "
        f"(unique across {trace_count} trace file(s))"
    )
    axis.set_xticks(range(len(sorted_shapes)))
    axis.set_xlim(-0.5, len(sorted_shapes) - 0.5)
    axis.set_xticklabels(sorted_shapes, rotation=90, fontsize=7)
    axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7, color="gray")
    axis.set_title("Conv3DV2 (red circles) vs Fconv (green diamonds)")
    axis.legend(markerscale=4)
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

    combined_df, used_paths = build_combined_profiler_df(paths)
    summary = print_convolution_share(used_paths, results_dir)
    summary_path = results_dir / "convolution_share.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    plot_merged_trace(combined_df, len(used_paths), output_path)
    if args.show:
        plt.show()
    else:
        plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
