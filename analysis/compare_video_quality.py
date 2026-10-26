#!/usr/bin/env python3

"""Compare output videos from matched ops-nn and Fconv inference runs."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

try:
    import cv2
    import numpy as np
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing video-quality dependency: {error.name}. "
        "Install the packages in requirements.txt."
    ) from error

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import (
    add_conv3d_ops_nn_arguments,
    analysis_roots,
    experiments_dir as default_experiments_dir,
    relative_path,
    results_dir,
)
from analysis.analyse_end2end import Run, discover_runs, experiment_details, vae_dtype
from analysis.manifest_query import manifest_matches_queries, parse_queries


CSV_FIELDS = (
    "vae_dtype",
    "model",
    "experiment",
    "run",
    "fconv_run",
    "baseline_video",
    "fconv_video",
    "frames",
    "width",
    "height",
    "baseline_fps",
    "fconv_fps",
    "mae",
    "rmse",
    "psnr_db",
    "mean_frame_psnr_db",
    "worst_frame_psnr_db",
    "mean_ssim",
    "worst_frame_ssim",
    "mean_cosine_similarity",
    "worst_frame_cosine_similarity",
    "temporal_rmse",
    "temporal_psnr_db",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Decode matched ops-nn/Fconv output videos into RGB frame tensors "
            "and report paired similarity metrics."
        )
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=None,
        help="Fconv experiment directory (default: experiments_<commit_label>).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV (default: results_<commit_label>/video_quality.csv).",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Only compare run.json manifests matching KEY=VALUE. KEY may be a "
            "dotted path or an unqualified field name. Repeat for AND queries."
        ),
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        help="Stop after this many successfully compared video pairs.",
    )
    add_conv3d_ops_nn_arguments(parser)
    return parser.parse_args()


def video_path(run: Run) -> Path:
    local = run.directory / "output.mp4"
    if local.is_file():
        return local
    recorded = run.manifest.get("output")
    if isinstance(recorded, str) and Path(recorded).is_file():
        return Path(recorded)
    raise ValueError(f"missing output video in {run.directory}")


def structural_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Compute standard channel-averaged SSIM for two RGB [0, 1] tensors."""
    c1 = 0.01**2
    c2 = 0.03**2
    mu_first = cv2.GaussianBlur(first, (11, 11), 1.5)
    mu_second = cv2.GaussianBlur(second, (11, 11), 1.5)
    first_squared = mu_first * mu_first
    second_squared = mu_second * mu_second
    product = mu_first * mu_second
    variance_first = cv2.GaussianBlur(first * first, (11, 11), 1.5) - first_squared
    variance_second = cv2.GaussianBlur(second * second, (11, 11), 1.5) - second_squared
    covariance = cv2.GaussianBlur(first * second, (11, 11), 1.5) - product
    numerator = (2 * product + c1) * (2 * covariance + c2)
    denominator = (first_squared + second_squared + c1) * (
        variance_first + variance_second + c2
    )
    return float(np.mean(numerator / np.maximum(denominator, np.finfo(np.float32).eps)))


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    first_flat = first.ravel()
    second_flat = second.ravel()
    denominator = float(np.linalg.norm(first_flat) * np.linalg.norm(second_flat))
    if denominator == 0:
        return 1.0 if np.array_equal(first, second) else 0.0
    return float(np.dot(first_flat, second_flat) / denominator)


def psnr_from_mse(mse: float) -> float:
    return math.inf if mse == 0 else 10 * math.log10(1.0 / mse)


def compare_videos(baseline_path: Path, fconv_path: Path) -> dict[str, float | int]:
    baseline = cv2.VideoCapture(str(baseline_path))
    fconv = cv2.VideoCapture(str(fconv_path))
    if not baseline.isOpened():
        raise ValueError(f"cannot decode {baseline_path}")
    if not fconv.isOpened():
        baseline.release()
        raise ValueError(f"cannot decode {fconv_path}")

    baseline_fps = float(baseline.get(cv2.CAP_PROP_FPS))
    fconv_fps = float(fconv.get(cv2.CAP_PROP_FPS))
    frames = 0
    width = height = 0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    element_count = 0
    frame_psnr: list[float] = []
    frame_ssim: list[float] = []
    frame_cosine: list[float] = []
    temporal_squared_error_sum = 0.0
    temporal_element_count = 0
    previous_baseline: np.ndarray | None = None
    previous_fconv: np.ndarray | None = None

    try:
        while True:
            baseline_ok, baseline_frame = baseline.read()
            fconv_ok, fconv_frame = fconv.read()
            if baseline_ok != fconv_ok:
                raise ValueError(
                    "decoded frame-count mismatch: one video ended before the other"
                )
            if not baseline_ok:
                break
            if baseline_frame.shape != fconv_frame.shape:
                raise ValueError(
                    f"frame {frames} shape mismatch: "
                    f"{baseline_frame.shape} != {fconv_frame.shape}"
                )

            # OpenCV decodes BGR uint8. Convert to RGB float tensors in [0, 1].
            first = cv2.cvtColor(baseline_frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            second = cv2.cvtColor(fconv_frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            height, width = first.shape[:2]
            difference = first - second
            frame_mse = float(np.mean(difference * difference))
            absolute_error_sum += float(np.sum(np.abs(difference), dtype=np.float64))
            squared_error_sum += float(np.sum(difference * difference, dtype=np.float64))
            element_count += difference.size
            frame_psnr.append(psnr_from_mse(frame_mse))
            frame_ssim.append(structural_similarity(first, second))
            frame_cosine.append(cosine_similarity(first, second))

            if previous_baseline is not None and previous_fconv is not None:
                temporal_difference = (first - previous_baseline) - (second - previous_fconv)
                temporal_squared_error_sum += float(
                    np.sum(temporal_difference * temporal_difference, dtype=np.float64)
                )
                temporal_element_count += temporal_difference.size
            previous_baseline = first
            previous_fconv = second
            frames += 1
    finally:
        baseline.release()
        fconv.release()

    if frames == 0 or element_count == 0:
        raise ValueError("videos contain no decodable frames")

    mse = squared_error_sum / element_count
    temporal_mse = (
        temporal_squared_error_sum / temporal_element_count
        if temporal_element_count else 0.0
    )
    return {
        "frames": frames,
        "width": width,
        "height": height,
        "baseline_fps": baseline_fps,
        "fconv_fps": fconv_fps,
        "mae": absolute_error_sum / element_count,
        "rmse": math.sqrt(mse),
        "psnr_db": psnr_from_mse(mse),
        "mean_frame_psnr_db": sum(frame_psnr) / len(frame_psnr),
        "worst_frame_psnr_db": min(frame_psnr),
        "mean_ssim": float(np.mean(frame_ssim)),
        "worst_frame_ssim": min(frame_ssim),
        "mean_cosine_similarity": float(np.mean(frame_cosine)),
        "worst_frame_cosine_similarity": min(frame_cosine),
        "temporal_rmse": math.sqrt(temporal_mse),
        "temporal_psnr_db": psnr_from_mse(temporal_mse),
    }


def matched_runs(runs: list[Run]):
    grouped: dict[str, dict[int, list[Run]]] = defaultdict(lambda: {0: [], 1: []})
    for run in runs:
        grouped[run.match_key][run.fconv_enabled].append(run)
    for match_key in sorted(grouped):
        yield from product(grouped[match_key][0], grouped[match_key][1])


def printable(value: object) -> str:
    if isinstance(value, float):
        if math.isinf(value):
            return "inf"
        return f"{value:.6g}"
    return str(value)


def print_table(rows: list[dict[str, object]]) -> None:
    fields = ("vae_dtype", "model", "experiment", "frames", "mae", "rmse", "psnr_db", "mean_ssim", "worst_frame_ssim")
    widths = {
        field: max(len(field), *(len(printable(row[field])) for row in rows))
        for field in fields
    }
    print("  ".join(field.ljust(widths[field]) for field in fields))
    print("  ".join("-" * widths[field] for field in fields))
    for row in rows:
        print("  ".join(printable(row[field]).ljust(widths[field]) for field in fields))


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
        roots = analysis_roots(
            experiments_dir,
            args.conv3d_ops_nn_experiments_dir,
            include_conv3d_ops_nn=not args.no_conv3d_ops_nn,
        )
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    output_path = (
        args.output.expanduser().resolve()
        if args.output else results_dir(experiments_dir) / "video_quality.csv"
    )

    runs = [
        run
        for root in roots
        for run in discover_runs(root)
        if manifest_matches_queries(run.manifest, queries)
    ]
    rows: list[dict[str, object]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing CSV progressively: {output_path}", flush=True)
    # Write directly to the final CSV and flush every completed comparison so
    # long analyses remain inspectable and preserve progress if interrupted.
    with output_path.open("w", newline="", encoding="utf-8") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        output_handle.flush()
        for baseline_run, fconv_run in matched_runs(runs):
            try:
                baseline_video = video_path(baseline_run)
                fconv_video = video_path(fconv_run)
                metrics = compare_videos(baseline_video, fconv_video)
                model, experiment, _ = experiment_details(baseline_run.manifest)
                row: dict[str, object] = {
                    "vae_dtype": vae_dtype(baseline_run.manifest),
                    "model": model,
                    "experiment": experiment,
                    "run": relative_path(baseline_run.directory, experiments_dir),
                    "fconv_run": relative_path(fconv_run.directory, experiments_dir),
                    "baseline_video": relative_path(baseline_video, experiments_dir),
                    "fconv_video": relative_path(fconv_video, experiments_dir),
                    **metrics,
                }
                rows.append(row)
                writer.writerow(row)
                output_handle.flush()
                print(
                    f"Compared pair {len(rows)}: {baseline_video} -> {fconv_video}",
                    flush=True,
                )
                if args.max_pairs is not None and len(rows) >= args.max_pairs:
                    break
            except (OSError, ValueError, cv2.error) as error:
                print(
                    f"Skipping {baseline_run.directory} -> {fconv_run.directory}: {error}",
                    file=sys.stderr,
                )

    if rows:
        print_table(rows)
    else:
        print("No matched video pairs were successfully compared", file=sys.stderr)
    print(f"Saved CSV: {output_path}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
