#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import (
    analysis_roots, discover_files,
    experiments_dir as default_experiments_dir, results_dir,
)

from analysis import analyse_traces as traces
from analysis.manifest_query import artifact_matches_queries, parse_queries


DEFAULT_BINS = 120


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot convolution throughput and speedup histograms.")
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
        "--dtype", type=str.upper, choices=tuple(traces.CLI_DTYPE_TO_PROFILER_DTYPE),
        help="Only this dtype (default: all).",
    )
    parser.add_argument("--bins", type=int, default=DEFAULT_BINS, help="Histogram bins (default: 120).")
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
    traces.add_sweep_fallback_arguments(parser)
    args = parser.parse_args()
    if args.bins <= 0:
        parser.error("--bins must be a positive integer")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")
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


def group_fallback_throughput(shapes):
    grouped = []
    for kernel, backend in zip(traces.SUPPORTED_KERNELS, ("conv3d_ops_nn", "fconv")):
        throughput = f"{backend}_tflops"
        measurements = shapes.loc[shapes[throughput].notna(), ["shape", "has_bias", throughput]]
        grouped.append(measurements.rename(columns={
            "shape": traces.GROUP_COL, "has_bias": traces.BIAS_COL, throughput: "tflops",
        }).assign(**{traces.KERNEL_COL: kernel}))
    return traces.pd.concat(grouped, ignore_index=True)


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
    paired = paired[paired[traces.CONV3D_OPS_NN_KERNEL_NAME] > 0]
    return paired[traces.FCONV_KERNEL_NAME] / paired[traces.CONV3D_OPS_NN_KERNEL_NAME]


def max_normalized_weights(values, bins):
    counts, _ = traces.np.histogram(values, bins=bins)
    max_count = counts.max()
    return traces.np.full(values.size, 1.0 / max_count)


def plot_histograms(
    grouped, output_path: Path, bins: int, dtype: str,
) -> None:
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
            label=traces.KERNEL_DISPLAY_NAMES[kernel],
        )

    throughput_axis.set_title(
        f"{dtype_label} combined per-shape throughput distribution"
    )
    throughput_axis.set_xlabel("Combined throughput (TFLOP/s)")
    throughput_axis.set_ylabel("Normalized occurrence (maximum = 1)")
    peak_mode, peak_tflops = traces.MMAD_PEAKS[dtype]
    throughput_axis.axvline(
        peak_tflops,
        color="red",
        linestyle="--",
        linewidth=1.5,
    )
    throughput_axis.annotate(
        f"{peak_mode} MMAD limit ({peak_tflops:.3f} TFLOP/s)",
        xy=(peak_tflops, 1), xycoords=("data", "axes fraction"),
        xytext=(-5, -5), textcoords="offset points", ha="right", va="top",
    )
    throughput_axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    throughput_axis.legend()

    speedups = paired_speedups(grouped)
    speedups = speedups[traces.np.isfinite(speedups)]
    if speedups.empty:
        speedup_axis.text(
            0.5,
            0.5,
            "No shapes contain both ops-nn and Fconv measurements",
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
            label="Fconv / ops-nn",
        )

    speedup_axis.axvline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Break-even (1x)",
    )
    speedup_axis.set_title(f"{dtype_label} paired-shape speedup distribution")
    speedup_axis.set_xlabel("Speedup (Fconv / ops-nn)")
    speedup_axis.set_ylabel("Normalized occurrence (maximum = 1)")
    speedup_axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    speedup_axis.legend()

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"Saved plot: {output_path}")


def main() -> int:
    args = parse_args()
    try:
        queries = parse_queries(args.query)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    dtypes = traces.selected_dtypes(args.dtype)
    experiments_dir = (args.fconv_experiments_dir or default_experiments_dir()).expanduser().resolve()
    try:
        roots = analysis_roots(experiments_dir, args.conv3d_ops_nn_experiments_dir)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    output_dir = results_dir(experiments_dir)
    try:
        sweeps = traces.load_sweep_fallbacks(
            output_dir, dtypes, args.sweep_fallback, args.no_sweep_fallback,
        )
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 2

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
        combined_df, summaries = traces.build_combined_profiler_df(
            paths,
            experiments_dir,
            dtypes,
            allow_empty=bool(sweeps),
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Loaded {len(summaries)} qualifying trace file(s)")
    for dtype in dtypes:
        dtype_df = combined_df[combined_df[traces.DTYPE_COL] == dtype]
        if dtype in sweeps:
            try:
                shapes = traces.with_sweep_fallback(
                    traces.trace_shape_performance(dtype_df, dtype), sweeps[dtype], dtype,
                )
            except (OSError, ValueError, KeyError) as error:
                print(error, file=sys.stderr)
                return 2
            grouped = group_fallback_throughput(shapes)
        elif not dtype_df.empty:
            grouped = aggregate_shape_throughput(dtype_df)
        else:
            grouped = traces.pd.DataFrame()

        if grouped.empty:
            print(f"Skipping {traces.dtype_display_name(dtype)}: no qualifying convolution measurements")
            continue

        output_base = args.output.expanduser().resolve() if args.output else output_dir / "trace_histograms.png"
        output_path = traces.dtype_output_path(output_base, dtype)
        plot_histograms(grouped, output_path, args.bins, dtype)

    traces.plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
