#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import (
    add_native_arguments, analysis_roots, discover_files,
    experiments_dir as default_experiments_dir, results_dir,
)

try:
    import analyse_traces as traces
except ModuleNotFoundError:
    from . import analyse_traces as traces


DEFAULT_BINS = 150


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Plot histograms of combined per-shape convolution throughput and "
            "paired-shape Fconv speedup."
        )
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=None,
        help="Defaults to experiments_<commit_label>. Fconv directory searched recursively for op_summary*.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Base plot path; the dtype is appended to its stem "
            "(default: <repo-dir>/results_<commit_label>/trace_histograms_<DTYPE>.png)."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str.upper,
        choices=tuple(traces.CLI_DTYPE_TO_PROFILER_DTYPE),
        help=(
            "Generate output only for this dtype. If omitted, generate FP32, "
            "BF16, and FP16 outputs."
        ),
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS,
        help=f"Number of histogram bins (default: {DEFAULT_BINS}).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the plot interactively after saving it.",
    )
    add_native_arguments(parser)
    args = parser.parse_args()
    if args.bins <= 0:
        parser.error("--bins must be a positive integer")
    return args


def aggregate_shape_throughput(combined_df):
    grouped = (
        combined_df.groupby(
            [traces.GROUP_COL, traces.BIAS_COL, traces.KERNEL_COL],
            sort=False,
            observed=True,
        )
        .agg(
            {
                "flops": "sum",
                "duration_with_overhead_us": "sum",
            }
        )
        .reset_index()
    )
    grouped["tflops"] = (
        grouped["flops"] / grouped["duration_with_overhead_us"] / 1e6
    )
    return grouped


def paired_speedups(grouped):
    throughput_by_kernel = grouped.pivot(
        index=[traces.GROUP_COL, traces.BIAS_COL],
        columns=traces.KERNEL_COL,
        values="tflops",
    )
    if not all(
        kernel in throughput_by_kernel.columns for kernel in traces.SUPPORTED_KERNELS
    ):
        return traces.pd.Series(dtype=float)

    paired = throughput_by_kernel.dropna(subset=list(traces.SUPPORTED_KERNELS))
    paired = paired[paired[traces.NATIVE_KERNEL_NAME] > 0]
    return paired[traces.FCONV_KERNEL_NAME] / paired[traces.NATIVE_KERNEL_NAME]


def max_normalized_weights(values, bins):
    counts, _ = traces.np.histogram(values, bins=bins)
    max_count = counts.max()
    return traces.np.full(values.size, 1.0 / max_count)


def plot_histograms(grouped, output_path: Path, bins: int, dtype: str) -> None:
    dtype_label = traces.dtype_display_name(dtype)
    figure, (throughput_axis, speedup_axis) = traces.plt.subplots(
        2,
        1,
        figsize=(14, 10),
    )

    finite_throughput = grouped.loc[
        traces.np.isfinite(grouped["tflops"]), "tflops"
    ]
    throughput_bins = traces.np.histogram_bin_edges(finite_throughput, bins=bins)
    for kernel in traces.SUPPORTED_KERNELS:
        values = grouped.loc[
            (grouped[traces.KERNEL_COL] == kernel)
            & traces.np.isfinite(grouped["tflops"]),
            "tflops",
        ]
        if values.empty:
            continue
        throughput_axis.hist(
            values,
            bins=throughput_bins,
            weights=max_normalized_weights(values, throughput_bins),
            alpha=0.5,
            color=traces.KERNEL_STYLES[kernel]["color"],
            label=kernel,
        )

    throughput_axis.set_title(
        f"{dtype_label} combined per-shape throughput distribution"
    )
    throughput_axis.set_xlabel("Combined throughput (TFLOP/s)")
    throughput_axis.set_ylabel("Normalized occurrence (maximum = 1)")
    throughput_axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    throughput_axis.legend()

    speedups = paired_speedups(grouped)
    speedups = speedups[traces.np.isfinite(speedups)]
    if speedups.empty:
        speedup_axis.text(
            0.5,
            0.5,
            "No shapes contain both Conv3DV2 and Fconv measurements",
            ha="center",
            va="center",
            transform=speedup_axis.transAxes,
        )
    else:
        speedup_axis.hist(
            speedups,
            bins=bins,
            weights=max_normalized_weights(speedups, bins),
            alpha=0.75,
            color="blue",
            label="Fconv / Conv3DV2",
        )

    speedup_axis.axvline(
        1.0,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label="Break-even (1x)",
    )
    speedup_axis.set_title(f"{dtype_label} paired-shape speedup distribution")
    speedup_axis.set_xlabel("Speedup (Fconv / Conv3DV2)")
    speedup_axis.set_ylabel("Normalized occurrence (maximum = 1)")
    speedup_axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    speedup_axis.legend()

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved plot: {output_path}")


def main() -> int:
    args = parse_args()
    dtypes = traces.selected_dtypes(args.dtype)
    experiments_dir = (args.experiments_dir or default_experiments_dir()).expanduser().resolve()
    try:
        roots = analysis_roots(experiments_dir, args.native_experiments_dir, include_native=not args.no_native)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    output_base_path = (
        args.output.expanduser().resolve()
        if args.output
        else results_dir(experiments_dir)
        / "trace_histograms.png"
    )

    paths = discover_files(roots, "op_summary*.csv")
    if not paths:
        print(f"No op_summary*.csv files found in {roots}", file=sys.stderr)
        return 2
    print(f"Discovered {len(paths)} op_summary file(s) in {roots}")
    combined_df, summaries = traces.build_combined_profiler_df(
        paths,
        experiments_dir,
        dtypes,
    )
    print(f"Loaded {len(summaries)} qualifying trace file(s)")
    for dtype in dtypes:
        dtype_df = combined_df[combined_df[traces.DTYPE_COL] == dtype]
        if dtype_df.empty:
            print(
                f"Skipping {traces.dtype_display_name(dtype)}: no qualifying "
                f"{' or '.join(traces.SUPPORTED_KERNELS)} rows"
            )
            continue
        grouped = aggregate_shape_throughput(dtype_df)
        output_path = traces.dtype_output_path(output_base_path, dtype)
        plot_histograms(grouped, output_path, args.bins, dtype)

    if args.show:
        traces.plt.show()
    else:
        traces.plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
