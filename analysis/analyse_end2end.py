#!/usr/bin/env python3

import argparse
import copy
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod
from pathlib import Path

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import (
    add_conv3d_ops_nn_arguments, analysis_roots,
    experiments_dir as default_experiments_dir, relative_path, results_dir,
)

from analysis.trace_shapes import canonical_convolution_shape, convolution_has_bias


from analysis.layout_overhead import conv3d_ops_nn_layout_assignments


RUN_DIRECTORY_RE = re.compile(r"\d{8}_\d{6}_\d{6}Z")
PROFILER_DIRECTORY_RE = re.compile(r"PROF_.+")
CONV3D_OPS_NN_KERNEL_NAME = "Conv3DV2"
FCONV_KERNEL_NAME = "Fconv"
METRICS = (
    "total_ms",
    "conv_ms",
    "conv_%",
    "conv3d_ops_nn_conv_ms",
    "conv3d_ops_nn_conv_%",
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
    parser = argparse.ArgumentParser(
        description=(
            "Match otherwise-identical profiled runs with FCONV_ENABLE=0 and 1 "
            "and write their before/after statistics to CSV."
        )
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=None,
        help="Defaults to experiments_<commit_label>. Fconv directory searched recursively for timestamped run directories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Base CSV path; _FP32/_BF16 is added before the extension.",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        help="Base plot path; _FP32/_BF16 is added before the extension.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        help="Base report path; _FP32/_BF16 is added before the extension.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        help="Stop after analyzing this many successfully matched run pairs.",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Only analyze run.json manifests matching KEY=VALUE. KEY may be a "
            "dotted path (for example environment.VAE_DTYPE) or an unqualified "
            "field name (for example VAE_DTYPE or model). Repeat for AND queries."
        ),
    )
    parser.add_argument(
        "--histogram",
        action="store_true",
        help=(
            "Plot metric distributions with experiment frequency on the Y-axis "
            "instead of plotting individual experiment configurations."
        ),
    )
    add_conv3d_ops_nn_arguments(parser)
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


def vae_dtype(manifest: dict[str, object]) -> str | None:
    """Return the effective VAE dtype; legacy manifests used FP32."""
    environment = manifest.get("environment")
    value = environment.get("VAE_DTYPE") if isinstance(environment, dict) else None
    normalized = str(value).strip().casefold() if value is not None else ""
    if normalized in {"", "fp32"}:
        return "FP32"
    if normalized == "bf16":
        return "BF16"
    return None


def parse_queries(expressions: list[str]) -> list[tuple[str, str]]:
    queries: list[tuple[str, str]] = []
    for expression in expressions:
        key, separator, value = expression.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"invalid --query {expression!r}; expected KEY=VALUE")
        queries.append((key, value))
    return queries


def _manifest_values(value: object, key: str) -> list[object]:
    """Return values at a dotted path or at every recursively matching leaf."""
    parts = key.split(".")
    if len(parts) > 1:
        current = value
        for part in parts:
            if not isinstance(current, dict) or part not in current:
                return []
            current = current[part]
        return [current]

    matches: list[object] = []
    if isinstance(value, dict):
        for field, item in value.items():
            if field == key:
                matches.append(item)
            matches.extend(_manifest_values(item, key))
    elif isinstance(value, list):
        for item in value:
            matches.extend(_manifest_values(item, key))
    return matches


def manifest_matches_queries(
    manifest: dict[str, object], queries: list[tuple[str, str]]
) -> bool:
    for key, expected in queries:
        values = _manifest_values(manifest, key)
        # Missing VAE_DTYPE in legacy manifests means the unchanged FP32 default.
        is_vae_dtype = key.split(".")[-1] == "VAE_DTYPE"
        if not values and is_vae_dtype:
            values = ["fp32"]
        if is_vae_dtype:
            matches = any(
                str(value).strip().casefold() == expected.strip().casefold()
                for value in values
            )
        else:
            matches = any(str(value) == expected for value in values)
        if not matches:
            return False
    return True


def dtype_output_path(path: Path, dtype: str) -> Path:
    return path.with_name(f"{path.stem}_{dtype}{path.suffix}")


def normalized_manifest(manifest: dict[str, object], run_dir: Path) -> str:
    """Return a stable representation with only run identity and Fconv removed."""
    normalized = copy.deepcopy(manifest)
    normalized.pop("timestamp_utc", None)

    # VAE_DTYPE was added after the first experiment manifests. The patcher's
    # unchanged/default behavior is FP32, so missing legacy metadata means fp32.
    environment = normalized.get("environment")
    if not isinstance(environment, dict):
        environment = {}
    else:
        environment = dict(environment)
    vae_dtype = environment.get("VAE_DTYPE")
    environment["VAE_DTYPE"] = (
        "fp32" if vae_dtype is None or not str(vae_dtype).strip()
        else str(vae_dtype).strip().lower()
    )
    normalized["environment"] = environment

    parameters = normalized.get("parameters")
    if isinstance(parameters, dict):
        # Optional arguments were added to newer manifests as explicit nulls.
        # Treat a missing optional value and an explicit null as equivalent.
        parameters = {
            key: value for key, value in parameters.items() if value is not None
        }
        # Artifact retention happens after profiling and does not change the
        # experiment itself.
        parameters.pop("keep_msprof_output", None)
        # Older run manifests predate the explicit sweep repetition index.
        parameters.setdefault("repetition", 1)
        normalized["parameters"] = parameters

    hardware = normalized.get("hardware")
    if isinstance(hardware, dict):
        hardware.pop("ASCEND_RT_VISIBLE_DEVICES", None)

    fconv = normalized.get("fconv")
    if isinstance(fconv, dict):
        fconv.pop("FCONV_ENABLE", None)
        # Build provenance should not prevent an otherwise identical conv3d_ops_nn
        # run from being paired with its Fconv-enabled counterpart.
        fconv.pop("FCONV_GIT_COMMIT", None)
        # The Fconv launcher adds this default; shared baseline runs may omit it.
        # Keep non-default allocator settings significant when pairing runs.
        if fconv.get("PYTORCH_NPU_ALLOC_CONF") == "expandable_segments:True":
            fconv.pop("PYTORCH_NPU_ALLOC_CONF")
        fconv = {key: value for key, value in fconv.items() if value is not None}
        if fconv:
            normalized["fconv"] = fconv
        else:
            normalized.pop("fconv", None)

    run_paths = {str(run_dir), str(run_dir.resolve())}
    # Migrated runs retain their original commands and output paths as provenance.
    recorded = manifest.get("profiler_output_directory")
    if isinstance(recorded, str) and recorded:
        run_paths.add(recorded)
    output = manifest.get("output")
    if isinstance(output, str) and output and Path(output).parent != Path("."):
        run_paths.add(str(Path(output).parent))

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


def discover_runs(experiments_dir: Path) -> list[Run]:
    runs: list[Run] = []
    for directory in sorted(
        path
        for path in experiments_dir.rglob("*")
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
        if manifest.get("status", "completed") != "completed" or manifest.get("return_code", 0) != 0:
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


def find_column(fieldnames: list[str], candidates: tuple[str, ...], path: Path) -> str:
    for name in candidates:
        if name in fieldnames:
            return name
    raise ValueError(f"{path} is missing one of these columns: {candidates}")


@lru_cache(maxsize=None)
def _analyze_trace(
    path: Path,
) -> tuple[dict[str, float], dict[str, dict[tuple[str, bool], float]], dict[str, Counter]]:
    """Parse one trace once and return both run and per-shape statistics."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        duration_col = find_column(
            fieldnames, ("Task Duration(us)", "Duration(us)"), path
        )
        name_col = find_column(fieldnames, ("Op Name", "Name"), path)
        type_col = find_column(fieldnames, ("OP Type", "Type"), path)
        input_shapes_col = find_column(fieldnames, ("Input Shapes",), path)
        output_shapes_col = find_column(fieldnames, ("Output Shapes",), path)
        rows = list(reader)

    durations: list[float] = []
    conv3d_ops_nn_positions: list[int] = []
    fconv_positions: list[int] = []
    conv3d_ops_nn_name = CONV3D_OPS_NN_KERNEL_NAME.casefold()
    fconv_name = FCONV_KERNEL_NAME.casefold()

    for position, row in enumerate(rows):
        try:
            duration = float(row.get(duration_col) or 0.0)
        except ValueError:
            duration = 0.0
        durations.append(duration)
        op_name = str(row.get(name_col) or "").strip().casefold()
        op_type = str(row.get(type_col) or "").strip().casefold()
        if op_name == conv3d_ops_nn_name or op_type == conv3d_ops_nn_name:
            conv3d_ops_nn_positions.append(position)
        if op_name == fconv_name or op_type == fconv_name:
            fconv_positions.append(position)

    assignments, ambiguous = conv3d_ops_nn_layout_assignments(rows, conv3d_ops_nn_positions, name_col, type_col)
    overhead_positions = set().union(*assignments.values()) if assignments else set()

    total_us = sum(durations)
    conv3d_ops_nn_us = sum(durations[position] for position in conv3d_ops_nn_positions)
    conv3d_ops_nn_us += sum(durations[position] for position in overhead_positions)
    fconv_us = sum(durations[position] for position in fconv_positions)
    conv_us = conv3d_ops_nn_us + fconv_us
    stats = {
        "total_ms": total_us / 1e3,
        "conv_ms": conv_us / 1e3,
        "conv_%": 100 * conv_us / total_us if total_us else 0.0,
        "conv3d_ops_nn_conv_ms": conv3d_ops_nn_us / 1e3,
        "conv3d_ops_nn_conv_%": 100 * conv3d_ops_nn_us / total_us if total_us else 0.0,
        "fconv_ms": fconv_us / 1e3,
        "fconv_%": 100 * fconv_us / total_us if total_us else 0.0,
    }

    convolution_stats: dict[str, dict[tuple[str, bool], float]] = {
        CONV3D_OPS_NN_KERNEL_NAME: defaultdict(float),
        FCONV_KERNEL_NAME: defaultdict(float),
    }
    conv3d_ops_nn_position_set = set(conv3d_ops_nn_positions)
    fconv_position_set = set(fconv_positions)
    counts = {CONV3D_OPS_NN_KERNEL_NAME: Counter(), FCONV_KERNEL_NAME: Counter()}
    for position in sorted(conv3d_ops_nn_position_set | fconv_position_set):
        if position in ambiguous:
            continue
        row = rows[position]
        kernel = (
            CONV3D_OPS_NN_KERNEL_NAME
            if position in conv3d_ops_nn_position_set
            else FCONV_KERNEL_NAME
        )
        try:
            shape = (
                canonical_convolution_shape(row.get(input_shapes_col), row.get(output_shapes_col)),
                convolution_has_bias(row.get(input_shapes_col), row.get(output_shapes_col)),
            )
        except ValueError:
            continue
        duration_us = durations[position]
        if kernel == CONV3D_OPS_NN_KERNEL_NAME:
            duration_us += sum(durations[i] for i in assignments[position])
        convolution_stats[kernel][shape] += duration_us / 1e3
        counts[kernel][shape] += 1

    return stats, convolution_stats, counts


def analyze_trace(
    path: Path,
) -> tuple[dict[str, float], dict[str, dict[tuple[str, bool], float]]]:
    stats, durations, _ = _analyze_trace(path)
    return stats, durations


def summarize_trace(path: Path) -> dict[str, float]:
    return analyze_trace(path)[0]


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
    conv3d_ops_nn_ms = sum(summary["conv3d_ops_nn_conv_ms"] for summary in summaries)
    fconv_ms = sum(summary["fconv_ms"] for summary in summaries)
    return trace_paths, {
        "total_ms": total_ms,
        "conv_ms": conv_ms,
        "conv_%": 100 * conv_ms / total_ms if total_ms else 0.0,
        "conv3d_ops_nn_conv_ms": conv3d_ops_nn_ms,
        "conv3d_ops_nn_conv_%": 100 * conv3d_ops_nn_ms / total_ms if total_ms else 0.0,
        "fconv_ms": fconv_ms,
        "fconv_%": 100 * fconv_ms / total_ms if total_ms else 0.0,
    }


def convolution_durations(trace_paths: list[Path]) -> dict[str, dict[tuple[str, bool], float]]:
    """Return milliseconds grouped by kernel, canonical shape and explicit bias presence."""
    result: dict[str, dict[tuple[str, bool], float]] = {
        CONV3D_OPS_NN_KERNEL_NAME: defaultdict(float),
        FCONV_KERNEL_NAME: defaultdict(float),
    }
    for path in trace_paths:
        trace_stats = analyze_trace(path)[1]
        for kernel in (CONV3D_OPS_NN_KERNEL_NAME, FCONV_KERNEL_NAME):
            for shape, duration_ms in trace_stats[kernel].items():
                result[kernel][shape] += duration_ms

    return result


def top_convolution_shapes(before_traces, after_traces, eligible_shapes,
                           before_stats, after_stats):
    """Compare per-call performance; percentages use all convolution/operation time."""
    measurements = []
    for paths, kernel, stats in (
        (before_traces, CONV3D_OPS_NN_KERNEL_NAME, before_stats),
        (after_traces, FCONV_KERNEL_NAME, after_stats),
    ):
        counts = Counter()
        durations = defaultdict(float)
        for path in paths:
            _, trace_durations, trace_counts = _analyze_trace(path)
            counts.update(trace_counts[kernel])
            for shape, duration in trace_durations[kernel].items():
                durations[shape] += duration
        measurements.append((counts, durations, stats))

    _, conv3d_ops_nn_durations, _ = measurements[0]
    # The conv3d_ops_nn convolution-time denominator is shared by every shape, so
    # sorting summed durations also sorts their proportions (including layout).
    ordered = sorted(eligible_shapes,
                     key=lambda shape: (-conv3d_ops_nn_durations[shape], shape))[:5]
    result = []
    for shape, has_bias in ordered:
        key = shape, has_bias
        _, weights, output = (
            [int(n) for n in part.strip().strip("()").split(",")]
            for part in shape.split(" -> ")
        )
        # Direct-convolution equivalent FLOPs, consistent for both implementations.
        flops = 2 * prod(output) * prod(weights[1:])
        entry = {"shape": shape, "has_bias": has_bias}
        for label, (counts, durations, stats) in zip(("conv3d_ops_nn", "fconv"), measurements):
            count, duration = counts[key], durations[key]
            mean_ms = duration / count
            entry[label] = {
                "count": count, "mean_ms": mean_ms, "total_ms": duration,
                "tflops": flops / (mean_ms * 1e9) if mean_ms > 0 else None,
                "conv_percent": 100 * duration / stats["conv_ms"] if stats["conv_ms"] else 0.0,
                "total_percent": 100 * duration / stats["total_ms"] if stats["total_ms"] else 0.0,
            }
        entry["speedup"] = (entry["conv3d_ops_nn"]["mean_ms"] / entry["fconv"]["mean_ms"]
                            if entry["fconv"]["mean_ms"] > 0 else None)
        result.append(entry)
    return result


def format_top_convolution_shapes(row) -> str:
    lines = [f"  {row['model']} | {row['_experiment_label']}"]
    lines.append(
        "  Matched convolution time: "
        f"conv3d_ops_nn={row['conv_ms']:.3f} ms, Fconv={row['fconv_conv_ms']:.3f} ms, "
        f"speedup={row['conv_speedup']:.3f}x"
    )
    lines.append(
        f"  Total operation time: conv3d_ops_nn={row['total_ms']:.3f} ms, "
        f"Fconv={row['fconv_total_ms']:.3f} ms, "
        f"speedup={row['end2end_speedup']:.3f}x"
    )
    lines.append(
        "  Non-convolution remainder: "
        f"conv3d_ops_nn={row['non_convolution_ms']:.3f} ms, "
        f"Fconv={row['fconv_non_convolution_ms']:.3f} ms, "
        f"difference={row['non_convolution_difference_ms']:.3f} ms "
        f"({row['non_convolution_difference_%']:.3f}%), "
        f"Fconv/conv3d_ops_nn={row['non_convolution_time_ratio']:.3f}x"
    )
    for index, entry in enumerate(row['_top_conv_shapes'], 1):
        speedup = entry['speedup']
        speedup_text = f"{speedup:.3f}x" if speedup is not None else "N/A"
        display_shape = entry['shape'].replace(' -> ', ', ', 1)
        lines.append(f"    {index}. {display_shape} | bias={entry['has_bias']} | speedup={speedup_text}")
        for label in ('conv3d_ops_nn', 'fconv'):
            stats = entry[label]
            throughput = stats['tflops']
            throughput_text = f"{throughput:.3f}" if throughput is not None else "N/A"
            lines.append(f"       {label:6s}: calls={stats['count']}, TFLOP/s={throughput_text}, "
                         f"mean={stats['mean_ms']:.6f} ms, "
                         f"total={stats['total_ms']:.6f} ms, "
                         f"{stats['total_percent']:.3f}% of total operation time")
    return "\n".join(lines)


def print_top_convolution_shapes(row):
    print(format_top_convolution_shapes(row), flush=True)


def restrict_to_eligible_convolutions(
    stats: dict[str, float], conv3d_ops_nn_ms: float, fconv_ms: float
) -> None:
    """Keep convolution metrics only for shapes run by both implementations."""
    conv_ms = conv3d_ops_nn_ms + fconv_ms
    total_ms = stats["total_ms"]
    stats.update(
        {
            "conv_ms": conv_ms,
            "conv_%": 100 * conv_ms / total_ms if total_ms else 0.0,
            "conv3d_ops_nn_conv_ms": conv3d_ops_nn_ms,
            "conv3d_ops_nn_conv_%": 100 * conv3d_ops_nn_ms / total_ms if total_ms else 0.0,
            "fconv_ms": fconv_ms,
            "fconv_%": 100 * fconv_ms / total_ms if total_ms else 0.0,
        }
    )


def relative_paths(paths: list[Path], experiments_dir: Path) -> str:
    return ";".join(relative_path(path, experiments_dir) for path in paths)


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
    label = f"{height}x{width} | {steps} steps | {frames} frames"

    def sortable(value: object) -> tuple[int, object]:
        return (0, value) if isinstance(value, (int, float)) else (1, str(value))

    return model, label, tuple(
        sortable(value) for value in (height, width, steps, frames)
    )


def comparison_row(before: Run, after: Run, experiments_dir: Path) -> dict[str, object]:
    before_traces, before_stats = summarize_run(before)
    after_traces, after_stats = summarize_run(after)
    before_durations = convolution_durations(before_traces)
    after_durations = convolution_durations(after_traces)
    before_shapes = set(before_durations[CONV3D_OPS_NN_KERNEL_NAME])
    after_shapes = set(after_durations[FCONV_KERNEL_NAME])
    eligible_shapes = before_shapes & after_shapes
    if not eligible_shapes:
        raise ValueError("pair has no matching shapes and bias settings executed by both Conv3DV2 and Fconv")
    after_only_shapes = after_shapes - before_shapes
    before_eligible_ms = sum(
        before_durations[CONV3D_OPS_NN_KERNEL_NAME][shape] for shape in eligible_shapes
    )
    after_eligible_ms = sum(
        after_durations[FCONV_KERNEL_NAME][shape] for shape in eligible_shapes
    )
    top_shapes = top_convolution_shapes(
        before_traces, after_traces, eligible_shapes, before_stats, after_stats
    )
    # Remove every detected convolution workload, not only shapes eligible for
    # the direct ops-nn/Fconv comparison. For ops-nn this includes attributed
    # layout operations; it also removes any fallback convolutions in either run.
    before_non_convolution = before_stats["total_ms"] - before_stats["conv_ms"]
    after_non_convolution = after_stats["total_ms"] - after_stats["conv_ms"]
    non_convolution_difference = abs(after_non_convolution - before_non_convolution)
    non_convolution_scale = max(before_non_convolution, after_non_convolution)
    restrict_to_eligible_convolutions(before_stats, before_eligible_ms, 0.0)
    restrict_to_eligible_convolutions(after_stats, 0.0, after_eligible_ms)
    before_total = before_stats["total_ms"]
    after_total = after_stats["total_ms"]
    model, experiment_label, experiment_sort_key = experiment_details(before.manifest)

    row: dict[str, object] = {
        "vae_dtype": vae_dtype(before.manifest),
        "model": model,
        "run": relative_path(before.directory, experiments_dir),
        "fconv_run": relative_path(after.directory, experiments_dir),
        "trace": relative_paths(before_traces, experiments_dir),
        "fconv_trace": relative_paths(after_traces, experiments_dir),
        "unique_conv_shapes": len(eligible_shapes),
        "fconv_unique_conv_shapes": len(eligible_shapes),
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
        "non_convolution_ms": before_non_convolution,
        "fconv_non_convolution_ms": after_non_convolution,
        "non_convolution_difference_ms": non_convolution_difference,
        "non_convolution_difference_%": (
            100 * non_convolution_difference / non_convolution_scale
            if non_convolution_scale else 0.0
        ),
        "non_convolution_time_ratio": (
            after_non_convolution / before_non_convolution
            if before_non_convolution else (1.0 if not after_non_convolution else 0.0)
        ),
        "_experiment_label": experiment_label,
        "_experiment_sort_key": experiment_sort_key,
        "_top_conv_shapes": top_shapes,
    }
    for metric in METRICS:
        row[metric] = before_stats[metric]
        row[f"fconv_{metric}"] = after_stats[metric]
    return row


def build_comparisons(
    runs: list[Run],
    experiments_dir: Path,
    max_pairs: int | None = None,
    report_handle=None,
) -> list[dict[str, object]]:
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
                row = comparison_row(before, after, experiments_dir)
                rows.append(row)
                report = (
                    f"-------\nMatched pair {len(rows)}: conv3d_ops_nn: {before.directory} "
                    f"Fconv: {after.directory}\n{format_top_convolution_shapes(row)}"
                )
                print(report, flush=True)
                if report_handle is not None:
                    print(report, file=report_handle, flush=True)
                if max_pairs is not None and len(rows) >= max_pairs:
                    return rows
            except (OSError, ValueError, csv.Error) as error:
                print(
                    f"Skipping pair {before.directory} -> {after.directory}: {error}",
                    file=sys.stderr,
                )
    return rows


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "vae_dtype",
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
        "non_convolution_ms",
        "fconv_non_convolution_ms",
        "non_convolution_difference_ms",
        "non_convolution_difference_%",
        "non_convolution_time_ratio",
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


def plot_comparisons(
    rows: list[dict[str, object]], output_path: Path, histogram: bool = False
) -> None:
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

    rows_by_model: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        rows_by_model[str(row["model"])].append(row)
    models = sorted(rows_by_model, key=str.casefold)
    for model in models:
        rows_by_model[model].sort(
            key=lambda row: (
                row["_experiment_sort_key"],
                row["run"],
                row["fconv_run"],
            )
        )

    if histogram:
        import numpy as np

        metric_values = (
            [
                float(row[key])
                for row in rows
                for key in ("conv_%", "fconv_conv_%")
            ],
            [float(row["conv_speedup"]) for row in rows],
            [float(row["end2end_speedup"]) for row in rows],
        )
        bin_edges = [np.histogram_bin_edges(values, bins="auto") for values in metric_values]
        figure, axes = plt.subplots(
            3,
            len(models),
            figsize=(max(8.0, 5.0 * len(models)), 13),
            squeeze=False,
            sharex="row",
            sharey="row",
        )

        for column, model in enumerate(models):
            ordered = rows_by_model[model]
            conv_share_axis = axes[0][column]
            conv_speedup_axis = axes[1][column]
            end2end_speedup_axis = axes[2][column]

            conv_share_axis.hist(
                [float(row["conv_%"]) for row in ordered],
                bins=bin_edges[0],
                alpha=0.65,
                label="conv3d_ops_nn",
            )
            conv_share_axis.hist(
                [float(row["fconv_conv_%"]) for row in ordered],
                bins=bin_edges[0],
                alpha=0.65,
                label="Fconv",
            )
            conv_share_axis.set_title(model)
            conv_share_axis.set_xlabel("Convolution time (%)")
            if column == 0:
                conv_share_axis.set_ylabel("Frequency")
                conv_share_axis.legend()

            conv_speedup_axis.hist(
                [float(row["conv_speedup"]) for row in ordered],
                bins=bin_edges[1],
                color="tab:purple",
                alpha=0.8,
            )
            conv_speedup_axis.axvline(
                1.0, color="red", linestyle="--", linewidth=1
            )
            conv_speedup_axis.set_xlabel("Convolution speedup (x)")
            if column == 0:
                conv_speedup_axis.set_ylabel("Frequency")

            end2end_speedup_axis.hist(
                [float(row["end2end_speedup"]) for row in ordered],
                bins=bin_edges[2],
                color="tab:green",
                alpha=0.8,
            )
            end2end_speedup_axis.axvline(
                1.0, color="red", linestyle="--", linewidth=1
            )
            end2end_speedup_axis.set_xlabel("Operation-time speedup (x)")
            if column == 0:
                end2end_speedup_axis.set_ylabel("Frequency")

            for axis in axes[:, column]:
                axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)

        figure.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        return

    model_widths = [max(4.0, 0.55 * len(rows_by_model[model])) for model in models]
    figure_width = min(60.0, max(10.0, sum(model_widths)))
    figure, axes = plt.subplots(
        3,
        len(models),
        figsize=(figure_width * 0.9, 13.5),
        squeeze=False,
        sharex="col",
        sharey="row",
        gridspec_kw={
            "height_ratios": [1.4, 1, 1],
            "width_ratios": model_widths,
        },
    )

    for column, model in enumerate(models):
        ordered = sorted(
            rows_by_model[model],
            key=lambda row: (
                row["_experiment_sort_key"],
                row["run"],
                row["fconv_run"],
            ),
        )
        base_labels = [str(row["_experiment_label"]) for row in ordered]
        label_totals = Counter(base_labels)
        label_counts: dict[str, int] = defaultdict(int)
        labels: list[str] = []
        for label in base_labels:
            label_counts[label] += 1
            if label_totals[label] > 1:
                label = f"{label}\npair {label_counts[label]}"
            labels.append(label)

        x_positions = list(range(len(ordered)))
        conv_share_axis = axes[0][column]
        conv_speedup_axis = axes[1][column]
        end2end_speedup_axis = axes[2][column]

        conv_share_axis.vlines(
            x_positions,
            [row["conv_%"] for row in ordered],
            [row["fconv_conv_%"] for row in ordered],
            color="0.6",
            linewidth=1,
            zorder=1,
        )
        conv_share_axis.plot(
            x_positions,
            [row["conv_%"] for row in ordered],
            marker="o",
            markersize=7,
            linestyle="none",
            zorder=2,
            label="conv3d_ops_nn",
        )
        conv_share_axis.plot(
            x_positions,
            [row["fconv_conv_%"] for row in ordered],
            marker="^",
            markersize=7,
            linestyle="none",
            zorder=2,
            label="Fconv",
        )
        conv_share_axis.set_title(model)
        if column == 0:
            conv_share_axis.set_ylabel("Convolution time (%)")
            conv_share_axis.legend()

        conv_speedup_axis.plot(
            x_positions,
            [row["conv_speedup"] for row in ordered],
            color="tab:purple",
            marker="o",
            markersize=7,
            linestyle="none",
        )
        conv_speedup_axis.axhline(
            1.0, color="red", linestyle="--", linewidth=1
        )
        if column == 0:
            conv_speedup_axis.set_ylabel("Convolution speedup (x)")

        end2end_speedup_axis.plot(
            x_positions,
            [row["end2end_speedup"] for row in ordered],
            color="tab:green",
            marker="o",
            markersize=7,
            linestyle="none",
        )
        end2end_speedup_axis.axhline(
            1.0, color="red", linestyle="--", linewidth=1
        )
        if column == 0:
            end2end_speedup_axis.set_ylabel("Operation-time speedup (x)")
        end2end_speedup_axis.set_xlabel("Resolution | steps | frames")
        end2end_speedup_axis.set_xticks(x_positions)
        end2end_speedup_axis.set_xticklabels(labels, rotation=90, fontsize=8)

        for axis in axes[:, column]:
            axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    if args.max_pairs is not None and args.max_pairs <= 0:
        print("--max-pairs must be a positive integer", file=sys.stderr)
        return 2
    try:
        queries = parse_queries(args.query)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    experiments_dir = (args.experiments_dir or default_experiments_dir()).expanduser().resolve()
    try:
        roots = analysis_roots(experiments_dir, args.conv3d_ops_nn_experiments_dir, include_conv3d_ops_nn=not args.no_conv3d_ops_nn)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    output_base = (
        args.output.expanduser().resolve()
        if args.output
        else results_dir(experiments_dir)
        / "end2end_comparison.csv"
    )
    plot_output_base = (
        args.plot_output.expanduser().resolve()
        if args.plot_output
        else results_dir(experiments_dir)
        / "end2end_comparison.png"
    )
    report_output_base = (
        args.report_output.expanduser().resolve()
        if args.report_output
        else results_dir(experiments_dir)
        / "report_end2end.txt"
    )

    runs_by_path = {
        run.directory: run
        for root in roots
        for run in discover_runs(root)
        if manifest_matches_queries(run.manifest, queries)
    }
    if queries:
        rendered_queries = ", ".join(f"{key}={value}" for key, value in queries)
        print(f"Query: {rendered_queries}")
        print(f"Matched {len(runs_by_path)} run manifest(s) before pairing")
    runs_by_dtype: dict[str, list[Run]] = {"FP32": [], "BF16": []}
    for run in runs_by_path.values():
        dtype = vae_dtype(run.manifest)
        if dtype is None:
            print(f"Skipping {run.directory}: unrecognized VAE_DTYPE value", file=sys.stderr)
            continue
        runs_by_dtype[dtype].append(run)

    for dtype in ("FP32", "BF16"):
        if queries and not runs_by_dtype[dtype]:
            continue
        output_path = dtype_output_path(output_base, dtype)
        plot_output_path = dtype_output_path(plot_output_base, dtype)
        report_output_path = dtype_output_path(report_output_base, dtype)
        report_output_path.parent.mkdir(parents=True, exist_ok=True)
        with report_output_path.open("w", encoding="utf-8") as report_handle:
            print(f"VAE dtype: {dtype}", file=report_handle)
            rows = build_comparisons(
                runs_by_dtype[dtype], experiments_dir, args.max_pairs, report_handle
            )
            print(f"Matched {len(rows)} before/after run pair(s)", file=report_handle)
        write_csv(rows, output_path)
        try:
            plot_comparisons(rows, plot_output_path, histogram=args.histogram)
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return 2
        print(f"{dtype}: matched {len(rows)} before/after run pair(s)")
        print(f"Saved report: {report_output_path}")
        print(f"Saved CSV: {output_path}")
        if rows:
            print(f"Saved plot: {plot_output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
