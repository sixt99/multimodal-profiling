#!/usr/bin/env python3

"""Plot convolution throughput and Fconv-relative speedup."""

import argparse
import sys
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing analysis dependency: {error.name}. "
        "Install numpy, pandas, and matplotlib before running this script."
    ) from error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.trace_shapes import check_measurement_source
from analysis.analyse_traces import (  # noqa: E402
    CLI_DTYPE_TO_PROFILER_DTYPE,
    MMAD_PEAKS,
    filter_comparison_shapes,
    format_logarithmic_tick,
    logarithmic_ticks,
    speedup_logarithmic_ticks,
)


TECHNIQUES = (
    ("conv3d_catlass", "CATLASS", "tab:green"),
    ("conv3d_ascendc", "AscendC", "tab:purple"),
    ("conv3d_ops_nn", "ops-nn", "tab:blue"),
    ("fconv", "Fconv", "tab:orange"),
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot throughput and Fconv-relative speedup from a standalone Conv3D CSV."
    )
    parser.add_argument(
        "input", type=Path,
        help="Standalone CSV, e.g. results/standalone/shapes_BF16.csv.",
    )
    parser.add_argument(
        "--output", type=Path,
        help="PNG path (default: <input directory>/convolution_sweep_analysis.png).",
    )
    parser.add_argument(
        "--report", type=Path,
        help="Text report path (default: convolution_sweep_report.txt beside the PNG).",
    )
    parser.add_argument(
        "--get-data-from-inference-traces", action="store_true",
        help="Load ops-nn/Fconv from shapes_<dtype>.csv matching the sweep dtype in the "
             "sibling inference directory. Keep CATLASS/AscendC from "
             "the supplied sweep CSV. Match by dtype, shape and bias. "
             "Default output names gain an _inference suffix.",
    )
    parser.add_argument(
        "--inference-traces-dir", type=Path,
        help="Override the inferred results directory when using "
             "--get-data-from-inference-traces.",
    )
    return parser.parse_args()


def error_column(technique: str) -> str:
    return "mean_abs_error" if technique == "fconv" else f"{technique}_mean_abs_error"


def format_intensity_tick(value: float, _position: int) -> str:
    """Keep the shared logarithmic x-axis labels compact enough not to overlap."""
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def require_columns(frame: pd.DataFrame) -> None:
    required = {"dtype", "arithmetic_intensity", "fconv_time_us", "fconv_tflops",
                "conv3d_ops_nn_time_us", "conv3d_ops_nn_tflops"}
    for technique in ("conv3d_catlass", "conv3d_ascendc"):
        columns = {f"{technique}_tflops", f"{technique}_time_us"}
        if columns & set(frame.columns):
            required.update(columns)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))


def load_inference_traces(
    sweep_path: Path, traces_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[Path]]:
    dtypes = pd.read_csv(sweep_path, usecols=["dtype"])["dtype"].dropna().astype(str).str.upper().unique()
    if len(dtypes) != 1 or dtypes[0] not in CLI_DTYPE_TO_PROFILER_DTYPE:
        raise ValueError("Inference-trace mode requires a sweep with exactly one dtype (BF16, FP32 or FP16)")
    dtype = dtypes[0]
    if traces_dir is None:
        for parent in sweep_path.parents:
            if parent.name == "standalone":
                traces_dir = parent.with_name("inference")
                break
            if parent.name == "fconv_sweep":  # Legacy nested sweep directory
                traces_dir = parent.parent
                break
        else:
            raise ValueError("Cannot infer the results directory: supply --inference-traces-dir")
    traces_dir = traces_dir.expanduser().resolve()
    trace_path = traces_dir / f"shapes_{dtype}.csv"
    if not trace_path.is_file():
        raise ValueError(f"Matching {dtype} inference-trace CSV not found: {trace_path}")
    traces = pd.read_csv(trace_path)
    check_measurement_source(traces.columns, trace_path, expected="inference")
    if "dtype" not in traces or not traces["dtype"].eq(dtype).all():
        raise ValueError(f"Inference-trace CSV must contain only {dtype} rows: {trace_path}")
    traces = filter_comparison_shapes(traces)
    return traces.replace([np.inf, -np.inf], np.nan), [trace_path]


def combine_trace_measurements(sweep: pd.DataFrame, traces: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Keep every source's shapes without filling trace gaps with sweep timings."""
    keys = ["dtype", "shape", "has_bias"]
    measurements = [
        f"{technique}_{metric}"
        for technique in ("conv3d_ops_nn", "fconv")
        for metric in ("tflops", "time_us")
    ]
    required = keys + ["arithmetic_intensity"] + measurements
    for name, frame, columns in (("trace", traces, required), ("sweep", sweep, keys)):
        missing = sorted(set(columns) - set(frame.columns))
        if missing:
            raise ValueError(f"{name} CSV is missing required columns: " + ", ".join(missing))
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"{name} CSV must have non-null, unique dtype/shape/bias keys")
    benchmark_columns = [
        column for column in sweep.columns
        if column.startswith(("conv3d_catlass_", "conv3d_ascendc_"))
    ]
    benchmarks = sweep[keys + ["arithmetic_intensity"] + benchmark_columns].rename(
        columns={"arithmetic_intensity": "sweep_arithmetic_intensity"}
    )
    combined = traces[required].merge(
        benchmarks, on=keys, how="outer", validate="one_to_one", indicator=True,
    )
    combined["arithmetic_intensity"] = combined["arithmetic_intensity"].combine_first(
        combined["sweep_arithmetic_intensity"]
    )
    matched = int(combined["_merge"].eq("both").sum())
    note = (
        f"Sources: ops-nn/Fconv = inference traces ({len(traces):,} shape/bias rows); "
        f"CATLASS/AscendC = isolated sweep ({len(sweep):,} rows).\n"
        f"Matched dtype/shape/bias keys: {matched:,}; trace-only: {len(traces) - matched:,}; "
        f"sweep-only: {len(sweep) - matched:,}.\n"
        "Trace rows aggregate occurrences; they are not individual inference calls.\n"
        "CATLASS/AscendC speedups compare sweep timings with trace Fconv timings "
        "for matching keys, not measurements from the same run.\n"
        "Unmatched/missing trace timings remain missing; sweep ops-nn/Fconv timings "
        "and Fconv error statistics are not substituted."
    )
    return combined.drop(columns=["sweep_arithmetic_intensity", "_merge"]), note


def plot(frame: pd.DataFrame, output_path: Path, source_note: str = "") -> str:
    frame = frame.loc[frame["arithmetic_intensity"].gt(0)].copy()
    frame = frame.sort_values("arithmetic_intensity", kind="stable")
    if frame.empty:
        raise ValueError("No convolution measurements remain after filtering")
    dtype_names = tuple(frame["dtype"].dropna().astype(str).unique())
    peak_limits = []
    for dtype_name in dtype_names:
        profiler_dtype = CLI_DTYPE_TO_PROFILER_DTYPE.get(dtype_name.upper(), dtype_name.upper())
        if profiler_dtype in MMAD_PEAKS:
            peak_limits.append(MMAD_PEAKS[profiler_dtype])

    techniques = [item for item in TECHNIQUES if f"{item[0]}_time_us" in frame]
    figure, axes = plt.subplots(
        2, len(techniques), figsize=(4.5 * len(techniques), 8), sharex=True,
        gridspec_kw={"height_ratios": [1, 1]},
    )
    for throughput_axis in axes[0, 1:]:
        throughput_axis.sharey(axes[0, 0])
        throughput_axis.tick_params(labelleft=False)

    for column, (technique, label, color) in enumerate(techniques):
        throughput_axis, speedup_axis = axes[:, column]
        throughput_name = f"{technique}_tflops"
        time_name = f"{technique}_time_us"

        measured = frame.loc[frame[throughput_name].gt(0)]
        throughput_axis.scatter(
            measured["arithmetic_intensity"], measured[throughput_name],
            s=5, alpha=0.65, color=color, marker="o",
            label=f"{label} ({len(measured):,} points)",
        )
        for peak_mode, peak_tflops in peak_limits:
            throughput_axis.axhline(
                peak_tflops,
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"{peak_mode} MMAD limit ({peak_tflops:.3f} TFLOP/s)",
                zorder=4,
            )
        throughput_axis.set_title(label)

        paired = frame.loc[frame[time_name].gt(0) & frame["fconv_time_us"].gt(0)]
        speedup = paired[time_name] / paired["fconv_time_us"]
        speedup_axis.scatter(
            paired["arithmetic_intensity"], speedup,
            s=5, alpha=0.65, color=color, marker="o",
            label=f"Fconv / {label} ({len(paired):,} paired points)", zorder=3,
        )
        speedup_axis.axhline(
            1, color="red", linestyle="--", linewidth=1.5, label="Break-even (1×)"
        )
        speedup_ticks, speedup_low, speedup_high = speedup_logarithmic_ticks(
            speedup.to_numpy()
        )
        if len(speedup_ticks) > 12:
            speedup_ticks = sorted(set(speedup_ticks[::2] + [1.0]))
        speedup_axis.set_yscale("log")
        speedup_axis.set_ylim(speedup_low, speedup_high)
        speedup_axis.yaxis.set_major_locator(FixedLocator(speedup_ticks))
        speedup_axis.yaxis.set_major_formatter(FuncFormatter(format_logarithmic_tick))
        speedup_axis.set_xlabel("Arithmetic intensity (FLOPs / tensor element)")

        speedup_legend_location = "upper left" if column == 0 else "upper right"
        for axis, legend_location in (
            (throughput_axis, "upper left"),
            (speedup_axis, speedup_legend_location),
        ):
            axis.grid(
                True, which="major", linestyle="--", linewidth=0.8,
                alpha=0.65, color="gray",
            )
            axis.minorticks_off()
            axis.legend(loc=legend_location, fontsize=8)

    throughput_names = [f"{technique}_tflops" for technique, _label, _color in techniques]
    peak_max = max((peak_tflops for _peak_mode, peak_tflops in peak_limits), default=0.0)
    throughput_max = max(frame[throughput_names].max().max(), peak_max)
    axes[0, 0].set_ylim(0, 1.05 * throughput_max)
    axes[0, 0].set_ylabel("Throughput (TFLOP/s)")
    axes[1, 0].set_ylabel("Speedup (Fconv / technique)")

    ticks, low, high = logarithmic_ticks(frame["arithmetic_intensity"].to_numpy())
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlim(low, high)
    axes[1, 0].xaxis.set_major_locator(FixedLocator(ticks))
    axes[1, 0].xaxis.set_major_formatter(FuncFormatter(format_intensity_tick))
    for axis in axes.flat:
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_minor_formatter(NullFormatter())

    dtypes = ", ".join(dtype_names)
    title = f"Conv3D sweep — {dtypes}"
    if source_note:
        title += "\nops-nn / Fconv: inference traces   |   CATLASS / AscendC: isolated sweep"
    figure.suptitle(title, y=0.995)
    figure.tight_layout(
        pad=0.6, w_pad=0.5, h_pad=0.4,
        rect=(0, 0, 1, 0.94 if source_note else 0.97),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    statistics = {}
    for technique, label, _color in techniques:
        throughput = frame.loc[
            frame[f"{technique}_tflops"].gt(0), f"{technique}_tflops"
        ]
        paired = frame.loc[
            frame[f"{technique}_time_us"].gt(0) & frame["fconv_time_us"].gt(0)
        ]
        relative = paired[f"{technique}_time_us"] / paired["fconv_time_us"]
        error_name = error_column(technique)
        errors = (
            frame.loc[frame[error_name].ge(0), error_name]
            if error_name in frame.columns else pd.Series(dtype=float)
        )
        statistics[label] = {
            "Throughput samples": f"{len(throughput):,}",
            "Median throughput (TFLOP/s)": (
                f"{throughput.median():.2f}" if len(throughput) else "—"
            ),
            "Paired speedup samples": f"{len(relative):,}",
            "Median Fconv speedup": f"{relative.median():.3f}×" if len(relative) else "—",
            "Geometric mean Fconv speedup": (
                f"{np.exp(np.log(relative).mean()):.3f}×" if len(relative) else "—"
            ),
            "Fconv speedup range": (
                f"{relative.min():.3f}–{relative.max():.3f}×" if len(relative) else "—"
            ),
            "Fconv wins (>1×)": (
                f"{relative.gt(1).sum():,} / {len(relative):,} "
                f"({relative.gt(1).mean():.1%})" if len(relative) else "—"
            ),
            "Error samples": f"{len(errors):,}" if len(errors) else "—",
            "Average of per-case mean abs. errors": (
                f"{errors.mean():.6g}" if len(errors) else "—"
            ),
            "Largest per-case mean abs. error": (
                f"{errors.max():.6g}" if len(errors) else "—"
            ),
        }

    summary = pd.DataFrame(statistics)
    summary.index.name = "Statistic"
    summary_text = "\n".join(line.rstrip() for line in summary.to_string().splitlines())
    report = "\n".join((
        summary_text,
        "",
        "Timings include correctness failures.",
        "Speedups use positive paired timings; sample counts can differ between comparisons.",
        "Errors are averaged equally across cases, not weighted by output size; missing data: —.",
        "Fconv versus itself is 1x throughout: all cases are ties.",
        "",
        f"Plot: {output_path}",
    ))
    return f"{source_note}\n\n{report}" if source_note else report


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input CSV does not exist: {input_path}")
    output_path = (
        args.output.expanduser().resolve()
        if args.output else input_path.with_name(
            "convolution_sweep_analysis_inference.png" if args.get_data_from_inference_traces
            else "convolution_sweep_analysis.png"
        )
    )
    report_path = (
        args.report.expanduser().resolve()
        if args.report else output_path.with_name(
            "convolution_sweep_report_inference.txt" if args.get_data_from_inference_traces
            else "convolution_sweep_report.txt"
        )
    )
    if args.inference_traces_dir and not args.get_data_from_inference_traces:
        raise SystemExit("--inference-traces-dir requires --get-data-from-inference-traces")
    analyse_csv(
        input_path, output_path, report_path,
        use_inference=args.get_data_from_inference_traces,
        traces_dir=args.inference_traces_dir,
    )


def analyse_csv(
    input_path: Path, output_path: Path, report_path: Path, *,
    use_inference: bool = False, traces_dir: Path | None = None,
    expected_dtype: str | None = None,
) -> None:
    """Generate one throughput and speedup plot and its summary report."""
    frame = pd.read_csv(input_path).replace([np.inf, -np.inf], np.nan)
    check_measurement_source(frame.columns, input_path, expected="standalone")
    require_columns(frame)
    if expected_dtype and not frame["dtype"].eq(expected_dtype).all():
        raise ValueError(f"{input_path} must contain only {expected_dtype} rows")
    source_note = ""
    if use_inference:
        traces, trace_paths = load_inference_traces(input_path, traces_dir)
        frame, source_note = combine_trace_measurements(frame, traces)
        source_note += f"\nSweep CSV: {input_path}\nTrace CSVs: " + ", ".join(map(str, trace_paths))
    report = plot(frame, output_path, source_note)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
