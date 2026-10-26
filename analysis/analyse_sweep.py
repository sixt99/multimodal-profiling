#!/usr/bin/env python3

"""Plot standalone convolution throughput, Fconv speedup, and absolute error."""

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
from analysis.analyse_traces import (  # noqa: E402
    CLI_DTYPE_TO_PROFILER_DTYPE,
    MMAD_PEAKS,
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

LEGEND_LOCATIONS = (
    ("upper left", "upper left", "upper right"),
    ("upper left", "upper right", "upper right"),
    ("upper left", "upper right", "upper right"),
    ("upper left", "upper right", "lower left"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot throughput, Fconv-relative speedup, and mean absolute error from by.csv."
    )
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path("by.csv"),
        help="Sweep CSV (default: by.csv in the current directory).",
    )
    parser.add_argument(
        "--output", type=Path,
        help="PNG path (default: <input directory>/convolution_sweep_analysis.png).",
    )
    parser.add_argument(
        "--report", type=Path,
        help="Text report path (default: convolution_sweep_report.txt beside the PNG).",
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
    required = {"dtype", "arithmetic_intensity", "fconv_time_us"}
    for technique, _label, _color in TECHNIQUES:
        required.update((f"{technique}_tflops", f"{technique}_time_us"))
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))


def plot(frame: pd.DataFrame, output_path: Path) -> str:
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

    figure, axes = plt.subplots(
        3, len(TECHNIQUES), figsize=(18, 11), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1]},
    )
    for throughput_axis in axes[0, 1:]:
        throughput_axis.sharey(axes[0, 0])
        throughput_axis.tick_params(labelleft=False)

    for column, (technique, label, color) in enumerate(TECHNIQUES):
        throughput_axis, speedup_axis, error_axis = axes[:, column]
        throughput_name = f"{technique}_tflops"
        time_name = f"{technique}_time_us"

        measured = frame.loc[frame[throughput_name].gt(0)]
        throughput_axis.scatter(
            measured["arithmetic_intensity"], measured[throughput_name],
            s=30, alpha=0.65, color=color, marker="o", label=label,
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
            s=30, alpha=0.65, color=color, marker="o",
            label=f"Fconv / {label}", zorder=3,
        )
        speedup_axis.axhline(
            1, color="red", linestyle="--", linewidth=1.5, label="Break-even (1×)"
        )
        ticks, low, high = speedup_logarithmic_ticks(speedup.to_numpy())
        if len(ticks) > 12:
            ticks = sorted(set(ticks[::2] + [1.0]))
        speedup_axis.set_yscale("log")
        speedup_axis.set_ylim(low, high)
        speedup_axis.yaxis.set_major_locator(FixedLocator(ticks))
        speedup_axis.yaxis.set_major_formatter(FuncFormatter(format_logarithmic_tick))

        error_name = error_column(technique)
        if error_name in frame.columns:
            errors = frame.loc[frame[error_name].notna() & frame[error_name].ge(0)]
            error_axis.scatter(
                errors["arithmetic_intensity"], errors[error_name],
                s=30, alpha=0.65, color=color, marker="o",
                label=f"{label} mean absolute error", zorder=3,
            )
        else:
            error_axis.plot(
                [], [], color="dimgray", marker="o", linestyle="none",
                label=f"{label} error not recorded",
            )
            error_axis.text(
                0.5, 0.5, "Mean absolute error not recorded",
                ha="center", va="center", transform=error_axis.transAxes,
                color="dimgray",
            )
        error_axis.set_xlabel("Arithmetic intensity (FLOPs / tensor element)")

        for axis, legend_location in zip(
            (throughput_axis, speedup_axis, error_axis), LEGEND_LOCATIONS[column]
        ):
            axis.grid(
                True, which="major", linestyle="--", linewidth=0.8,
                alpha=0.65, color="gray",
            )
            axis.minorticks_off()
            axis.legend(loc=legend_location, fontsize=8)

    error_names = [error_column(technique) for technique, _label, _color in TECHNIQUES]
    error_names = [name for name in error_names if name in frame.columns]
    error_max = frame[error_names].where(frame[error_names].ge(0)).max().max()
    for error_axis in axes[2]:
        error_axis.set_ylim(
            -0.03 * error_max if error_max > 0 else -0.01,
            1.05 * error_max if error_max > 0 else 0.01,
        )
    axes[2, 0].set_ylabel("Mean absolute error")

    throughput_names = [f"{technique}_tflops" for technique, _label, _color in TECHNIQUES]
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
    figure.suptitle(f"Conv3D sweep — {dtypes}", y=0.995)
    figure.tight_layout(pad=0.6, w_pad=0.5, h_pad=0.4, rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    statistics = {}
    for technique, label, _color in TECHNIQUES:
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
    return "\n".join((
        summary_text,
        "",
        "Timings include correctness failures.",
        "Speedups use positive paired timings; sample counts can differ between comparisons.",
        "Errors are averaged equally across cases, not weighted by output size; missing data: —.",
        "Fconv versus itself is 1x throughout: all cases are ties.",
        "",
        f"Plot: {output_path}",
    ))


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input CSV does not exist: {input_path}")
    output_path = (
        args.output.expanduser().resolve()
        if args.output else input_path.with_name("convolution_sweep_analysis.png")
    )
    report_path = (
        args.report.expanduser().resolve()
        if args.report else output_path.with_name("convolution_sweep_report.txt")
    )
    frame = pd.read_csv(input_path).replace([np.inf, -np.inf], np.nan)
    require_columns(frame)
    report = plot(frame, output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
