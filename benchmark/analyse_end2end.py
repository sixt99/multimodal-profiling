#!/usr/bin/env python3

import argparse
import copy
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path


RUN_DIRECTORY_RE = re.compile(r"\d{8}_\d{6}_\d{6}Z")
PROFILER_DIRECTORY_RE = re.compile(r"PROF_.+")
NATIVE_KERNEL_NAME = "Conv3DV2"
FCONV_KERNEL_NAME = "Fconv"
METRICS = (
    "total_ms",
    "conv_ms",
    "conv_%",
    "native_conv_ms",
    "native_conv_%",
    "fconv_ms",
    "fconv_%",
)


@dataclass(frozen=True)
class Run:
    directory: Path
    profiler_directories: tuple[Path, ...]
    manifest: dict[str, object]
    fconv_enabled: int
    match_key: str


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Match otherwise-identical profiled runs with FCONV_ENABLE=0 and 1 "
            "and write their before/after statistics to CSV."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=repo_dir / "results",
        help="Directory searched recursively for timestamped run directories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV path (default: <repo-dir>/analysis/end2end_comparison.csv).",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        help="Plot path (default: <repo-dir>/analysis/end2end_comparison.png).",
    )
    return parser.parse_args()


def fconv_setting(manifest: dict[str, object]) -> int | None:
    fconv = manifest.get("fconv")
    if fconv is None:
        return 0
    if not isinstance(fconv, dict):
        return None
    value = fconv.get("FCONV_ENABLE")
    normalized = str(value).strip().casefold() if value is not None else ""
    if normalized in {"", "0", "false", "no", "off"}:
        return 0
    if normalized in {"1", "true", "yes", "on"}:
        return 1
    return None


def normalized_manifest(manifest: dict[str, object], run_dir: Path) -> str:
    """Return a stable representation with only run identity and Fconv removed."""
    normalized = copy.deepcopy(manifest)
    normalized.pop("timestamp_utc", None)

    parameters = normalized.get("parameters")
    if isinstance(parameters, dict):
        # Older run manifests predate the explicit sweep repetition index.
        parameters.setdefault("repetition", 1)

    hardware = normalized.get("hardware")
    if isinstance(hardware, dict):
        hardware.pop("ASCEND_RT_VISIBLE_DEVICES", None)

    fconv = normalized.get("fconv")
    if isinstance(fconv, dict):
        fconv.pop("FCONV_ENABLE", None)
        fconv = {key: value for key, value in fconv.items() if value is not None}
        if fconv:
            normalized["fconv"] = fconv
        else:
            normalized.pop("fconv", None)

    run_paths = {str(run_dir), str(run_dir.resolve())}

    def normalize_value(value):
        if isinstance(value, dict):
            return {key: normalize_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize_value(item) for item in value]
        if isinstance(value, str):
            for run_path in sorted(run_paths, key=len, reverse=True):
                value = value.replace(run_path, "<RUN_DIR>")
            value = value.replace(run_dir.name, "<RUN_ID>")
            return value
        return value

    return json.dumps(
        normalize_value(normalized), sort_keys=True, separators=(",", ":")
    )


def discover_runs(results_dir: Path) -> list[Run]:
    runs: list[Run] = []
    for directory in sorted(
        path
        for path in results_dir.rglob("*")
        if path.is_dir() and RUN_DIRECTORY_RE.fullmatch(path.name)
    ):
        manifest_path = directory / "run.json"
        profiler_directories = tuple(
            sorted(
                child
                for child in directory.iterdir()
                if child.is_dir() and PROFILER_DIRECTORY_RE.fullmatch(child.name)
            )
        )
        if not manifest_path.is_file() or not profiler_directories:
            continue

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Skipping {directory}: cannot read run.json: {error}", file=sys.stderr)
            continue
        if not isinstance(manifest, dict):
            print(f"Skipping {directory}: run.json is not an object", file=sys.stderr)
            continue

        enabled = fconv_setting(manifest)
        if enabled is None:
            print(
                f"Skipping {directory}: unrecognized FCONV_ENABLE value",
                file=sys.stderr,
            )
            continue
        runs.append(
            Run(
                directory=directory,
                profiler_directories=profiler_directories,
                manifest=manifest,
                fconv_enabled=enabled,
                match_key=normalized_manifest(manifest, directory),
            )
        )
    return runs


def find_column(fieldnames: list[str], alternatives: tuple[str, ...], path: Path) -> str:
    for name in alternatives:
        if name in fieldnames:
            return name
    raise ValueError(f"{path} is missing one of these columns: {alternatives}")


def summarize_trace(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        duration_col = find_column(
            fieldnames, ("Task Duration(us)", "Duration(us)"), path
        )
        name_col = find_column(fieldnames, ("Op Name", "Name"), path)
        type_col = find_column(fieldnames, ("OP Type", "Type"), path)
        rows = list(reader)

    durations: list[float] = []
    native_positions: list[int] = []
    fconv_positions: list[int] = []
    layout_overhead: list[bool] = []
    native_name = NATIVE_KERNEL_NAME.casefold()
    fconv_name = FCONV_KERNEL_NAME.casefold()

    for position, row in enumerate(rows):
        try:
            duration = float(row.get(duration_col) or 0.0)
        except ValueError:
            duration = 0.0
        durations.append(duration)
        op_name = str(row.get(name_col) or "").strip().casefold()
        op_type = str(row.get(type_col) or "").strip().casefold()
        if op_name == native_name or op_type == native_name:
            native_positions.append(position)
        if op_name == fconv_name or op_type == fconv_name:
            fconv_positions.append(position)
        layout_overhead.append("transdata" in op_name)

    overhead_positions: set[int] = set()
    for position in native_positions:
        for neighbour in (position - 3, position - 2, position - 1, position + 1):
            if 0 <= neighbour < len(rows) and layout_overhead[neighbour]:
                overhead_positions.add(neighbour)

    total_us = sum(durations)
    native_us = sum(durations[position] for position in native_positions)
    native_us += sum(durations[position] for position in overhead_positions)
    fconv_us = sum(durations[position] for position in fconv_positions)
    conv_us = native_us + fconv_us
    return {
        "total_ms": total_us / 1e3,
        "conv_ms": conv_us / 1e3,
        "conv_%": 100 * conv_us / total_us if total_us else 0.0,
        "native_conv_ms": native_us / 1e3,
        "native_conv_%": 100 * native_us / total_us if total_us else 0.0,
        "fconv_ms": fconv_us / 1e3,
        "fconv_%": 100 * fconv_us / total_us if total_us else 0.0,
    }


def summarize_run(run: Run) -> tuple[list[Path], dict[str, float]]:
    trace_paths = sorted(
        {
            path
            for profiler_dir in run.profiler_directories
            for path in profiler_dir.rglob("op_summary*.csv")
            if path.is_file()
        }
    )
    if not trace_paths:
        raise ValueError("profiler directory contains no op_summary*.csv file")

    summaries = [summarize_trace(path) for path in trace_paths]
    total_ms = sum(summary["total_ms"] for summary in summaries)
    conv_ms = sum(summary["conv_ms"] for summary in summaries)
    native_ms = sum(summary["native_conv_ms"] for summary in summaries)
    fconv_ms = sum(summary["fconv_ms"] for summary in summaries)
    return trace_paths, {
        "total_ms": total_ms,
        "conv_ms": conv_ms,
        "conv_%": 100 * conv_ms / total_ms if total_ms else 0.0,
        "native_conv_ms": native_ms,
        "native_conv_%": 100 * native_ms / total_ms if total_ms else 0.0,
        "fconv_ms": fconv_ms,
        "fconv_%": 100 * fconv_ms / total_ms if total_ms else 0.0,
    }


def clean_shape_string(value: object) -> str:
    return str(value).strip().strip('()"')


def shape_integers(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",")]


def canonical_convolution_shape(input_shapes: object, output_shapes: object) -> str:
    """Normalize direct and blocked profiler shapes to Fconv's valid-conv view."""
    input_shape_text = clean_shape_string(input_shapes)
    output_shape_text = clean_shape_string(output_shapes)
    input_parts = [clean_shape_string(part) for part in input_shape_text.split(";")]
    inputs = shape_integers(input_parts[0])
    weights = shape_integers(input_parts[1]) if len(input_parts) >= 2 else []
    outputs = shape_integers(output_shape_text)

    if len(inputs) == 5:
        if len(weights) != 5 or len(outputs) != 5:
            raise ValueError(f"invalid direct convolution shape: {input_shape_text}")
    elif len(inputs) == 6:
        if len(weights) != 4 or len(outputs) != 6:
            raise ValueError(f"invalid blocked convolution shape: {input_shape_text}")
        n, _depth, c1, _height, _width, c0 = inputs
        out_n, out_depth, out_c1, out_height, out_width, out_c0 = outputs
        channels = c1 * c0
        out_channels = out_c1 * out_c0
        kernel_volume = weights[0] // c1
        kernel = round(kernel_volume ** (1 / 3))
        if kernel**3 != kernel_volume:
            raise ValueError(
                f"cannot decode non-cubic Conv3D weight shape: {weights}"
            )

        # Native Conv3DV2 keeps padding as an operator attribute, whereas the
        # adapter materializes it with F.pad before dispatching valid-only Fconv.
        # Express both sides using the padded input seen by the Fconv kernel.
        inputs = [
            n,
            channels,
            out_depth + kernel - 1,
            out_height + kernel - 1,
            out_width + kernel - 1,
        ]
        weights = [out_channels, channels, kernel, kernel, kernel]
        outputs = [out_n, out_channels, out_depth, out_height, out_width]
    else:
        raise ValueError(f"unsupported convolution input shape: {inputs}")

    return " ".join(
        f"({','.join(map(str, dimensions))})"
        for dimensions in (inputs, weights, outputs)
    )


def convolution_shapes(trace_paths: list[Path]) -> set[str]:
    """Return unique canonical Conv3DV2 and Fconv shapes from profiler CSVs."""
    shapes: set[str] = set()
    kernel_names = {NATIVE_KERNEL_NAME.casefold(), FCONV_KERNEL_NAME.casefold()}

    for path in trace_paths:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            name_col = find_column(fieldnames, ("Op Name", "Name"), path)
            type_col = find_column(fieldnames, ("OP Type", "Type"), path)
            input_shapes_col = find_column(fieldnames, ("Input Shapes",), path)
            output_shapes_col = find_column(fieldnames, ("Output Shapes",), path)
            for row in reader:
                op_name = str(row.get(name_col) or "").strip().casefold()
                op_type = str(row.get(type_col) or "").strip().casefold()
                if op_name not in kernel_names and op_type not in kernel_names:
                    continue
                shapes.add(
                    canonical_convolution_shape(
                        row.get(input_shapes_col), row.get(output_shapes_col)
                    )
                )

    return shapes


def relative_paths(paths: list[Path], results_dir: Path) -> str:
    return ";".join(str(path.relative_to(results_dir)) for path in paths)


def experiment_details(
    manifest: dict[str, object],
) -> tuple[str, str, tuple[object, ...]]:
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        parameters = {}
    model_value = parameters.get("model", "?")
    model = Path(str(model_value)).name if model_value != "?" else "?"
    height = parameters.get("height", "?")
    width = parameters.get("width", "?")
    frames = parameters.get("num_frames", "?")
    steps = parameters.get("num_inference_steps", "?")
    label = f"{model}\n{height}x{width}\n{frames} frames | {steps} steps"

    def sortable(value: object) -> tuple[int, object]:
        return (0, value) if isinstance(value, (int, float)) else (1, str(value))

    return model, label, tuple(
        sortable(value) for value in (model, height, width, frames, steps)
    )


def comparison_row(before: Run, after: Run, results_dir: Path) -> dict[str, object]:
    before_traces, before_stats = summarize_run(before)
    after_traces, after_stats = summarize_run(after)
    before_shapes = convolution_shapes(before_traces)
    after_shapes = convolution_shapes(after_traces)
    after_only_shapes = after_shapes - before_shapes
    before_total = before_stats["total_ms"]
    after_total = after_stats["total_ms"]
    model, experiment_label, experiment_sort_key = experiment_details(before.manifest)

    row: dict[str, object] = {
        "model": model,
        "run": str(before.directory.relative_to(results_dir)),
        "fconv_run": str(after.directory.relative_to(results_dir)),
        "trace": relative_paths(before_traces, results_dir),
        "fconv_trace": relative_paths(after_traces, results_dir),
        "unique_conv_shapes": len(before_shapes),
        "fconv_unique_conv_shapes": len(after_shapes),
        "fconv_only_unique_conv_shapes": len(after_only_shapes),
        "total_ms_delta": after_total - before_total,
        "total_ms_change_%": (
            100 * (after_total - before_total) / before_total if before_total else 0.0
        ),
        "conv_speedup": (
            before_stats["conv_ms"] / after_stats["conv_ms"]
            if after_stats["conv_ms"]
            else 0.0
        ),
        "end2end_speedup": before_total / after_total if after_total else 0.0,
        "_experiment_label": experiment_label,
        "_experiment_sort_key": experiment_sort_key,
    }
    for metric in METRICS:
        row[metric] = before_stats[metric]
        row[f"fconv_{metric}"] = after_stats[metric]
    return row


def build_comparisons(runs: list[Run], results_dir: Path) -> list[dict[str, object]]:
    grouped: dict[str, dict[int, list[Run]]] = defaultdict(
        lambda: {0: [], 1: []}
    )
    for run in runs:
        grouped[run.match_key][run.fconv_enabled].append(run)

    rows: list[dict[str, object]] = []
    for match_key in sorted(grouped):
        variants = grouped[match_key]
        for before, after in product(variants[0], variants[1]):
            try:
                row = comparison_row(before, after, results_dir)
                rows.append(row)
                print(
                    f"Matched pair {len(rows)}: native={row['run']} "
                    f"Fconv={row['fconv_run']}",
                    flush=True,
                )
                print(
                    "  Unique convolution shapes: "
                    f"native={row['unique_conv_shapes']}, "
                    f"Fconv run={row['fconv_unique_conv_shapes']}, "
                    "present only in Fconv run="
                    f"{row['fconv_only_unique_conv_shapes']}",
                    flush=True,
                )
            except (OSError, ValueError, csv.Error) as error:
                print(
                    f"Skipping pair {before.directory} -> {after.directory}: {error}",
                    file=sys.stderr,
                )
    return rows


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "model",
        "run",
        "fconv_run",
        "trace",
        "fconv_trace",
        "unique_conv_shapes",
        "fconv_unique_conv_shapes",
        "fconv_only_unique_conv_shapes",
        "total_ms",
        "fconv_total_ms",
        "total_ms_delta",
        "total_ms_change_%",
        "conv_speedup",
        "end2end_speedup",
    ]
    for metric in METRICS[1:]:
        fieldnames.extend((metric, f"fconv_{metric}"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fieldnames} for row in rows
        )


def plot_comparisons(rows: list[dict[str, object]], output_path: Path) -> None:
    if not rows:
        print("No matched pairs to plot", file=sys.stderr)
        return

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise RuntimeError(
            f"Cannot create plot because {error.name} is not installed"
        ) from error

    ordered = sorted(
        rows,
        key=lambda row: (row["_experiment_sort_key"], row["run"], row["fconv_run"]),
    )
    base_labels = [str(row["_experiment_label"]) for row in ordered]
    label_totals = {label: base_labels.count(label) for label in set(base_labels)}
    label_counts: dict[str, int] = defaultdict(int)
    labels: list[str] = []
    for label in base_labels:
        label_counts[label] += 1
        if label_totals[label] > 1:
            label = f"{label}\npair {label_counts[label]}"
        labels.append(label)

    x_positions = list(range(len(ordered)))
    figure_width = max(14.0, min(40.0, 0.65 * len(ordered)))
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(figure_width, 15),
        sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1, 1]},
    )
    conv_share_axis, conv_speedup_axis, end2end_speedup_axis = axes

    conv_share_axis.plot(
        x_positions,
        [row["conv_%"] for row in ordered],
        marker="o",
        label="Standard convolution",
    )
    conv_share_axis.plot(
        x_positions,
        [row["fconv_conv_%"] for row in ordered],
        marker="^",
        label="Fconv",
    )
    conv_share_axis.set_ylabel("Convolution time (%)")
    conv_share_axis.set_title("Convolution share of total profiled time")
    conv_share_axis.legend()

    conv_speedup_axis.plot(
        x_positions,
        [row["conv_speedup"] for row in ordered],
        color="tab:purple",
        marker="o",
    )
    conv_speedup_axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
    conv_speedup_axis.set_ylabel("Speedup (x)")
    conv_speedup_axis.set_title(
        "Convolution speedup (standard conv_ms / Fconv-run conv_ms)"
    )

    end2end_speedup_axis.plot(
        x_positions,
        [row["end2end_speedup"] for row in ordered],
        color="tab:green",
        marker="o",
    )
    end2end_speedup_axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
    end2end_speedup_axis.set_ylabel("Speedup (x)")
    end2end_speedup_axis.set_title(
        "End-to-end speedup (standard total_ms / Fconv-run total_ms)"
    )
    end2end_speedup_axis.set_xlabel("Experiment (model, resolution, frames, steps)")
    end2end_speedup_axis.set_xticks(x_positions)
    end2end_speedup_axis.set_xticklabels(labels, rotation=90, fontsize=8)

    for axis in axes:
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.is_dir():
        print(f"Results directory does not exist: {results_dir}", file=sys.stderr)
        return 2
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else Path(__file__).resolve().parent.parent
        / "analysis"
        / "end2end_comparison.csv"
    )
    plot_output_path = (
        args.plot_output.expanduser().resolve()
        if args.plot_output
        else Path(__file__).resolve().parent.parent
        / "analysis"
        / "end2end_comparison.png"
    )

    runs = discover_runs(results_dir)
    rows = build_comparisons(runs, results_dir)
    write_csv(rows, output_path)
    try:
        plot_comparisons(rows, plot_output_path)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Matched {len(rows)} before/after run pair(s)")
    print(f"Saved CSV: {output_path}")
    if rows:
        print(f"Saved plot: {plot_output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
