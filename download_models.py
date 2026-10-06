#!/usr/bin/env python3
"""Download the image-to-video checkpoints used by this repository.

Downloads are resumable through huggingface_hub. By default, LTX-2's
Diffusers pipeline is downloaded without the optional standalone checkpoints,
demo video, and latent upscalers that duplicate a large amount of data.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    directory_name: str
    ignore_patterns: tuple[str, ...] = ()


MODELS = (
    ModelSpec(
        name="wan",
        repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        directory_name="Wan2.2-I2V-A14B-Diffusers",
    ),
    ModelSpec(
        name="ltx2",
        repo_id="Lightricks/LTX-2",
        directory_name="LTX-2",
        ignore_patterns=(
            "ltx-2-19b-dev.safetensors",
            "ltx-2-19b-dev-fp8.safetensors",
            "ltx-2-19b-dev-fp4.safetensors",
            "ltx-2-19b-distilled.safetensors",
            "ltx-2-19b-distilled-fp8.safetensors",
            "ltx-2-19b-distilled-lora-384.safetensors",
            "ltx-2-spatial-upscaler-x2-1.0.safetensors",
            "ltx-2-temporal-upscaler-x2-1.0.safetensors",
            "ltx-2-running-local.mp4",
        ),
    ),
    ModelSpec(
        name="hunyuan-33ch",
        repo_id="hunyuanvideo-community/HunyuanVideo-I2V-33ch",
        directory_name="HunyuanVideo-I2V-33ch",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Wan2.2 I2V, LTX-2, and HunyuanVideo I2V checkpoints."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("MODEL_DIR", "/data/weights")),
        help="Parent directory for model folders (default: MODEL_DIR or /data/weights).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[model.name for model in MODELS],
        default=[model.name for model in MODELS],
        help="Models to download (default: all).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum concurrent files per model (default: 8).",
    )
    parser.add_argument(
        "--full-ltx2",
        action="store_true",
        help="Download all LTX-2 files, including redundant standalone checkpoints and upscalers.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected repositories and destinations without downloading.",
    )
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    return args


def selected_models(names: list[str]) -> list[ModelSpec]:
    requested = set(names)
    return [model for model in MODELS if model.name in requested]


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    models = selected_models(args.models)

    print(f"Destination root: {output_dir}")
    for model in models:
        destination = output_dir / model.directory_name
        mode = "full snapshot"
        if model.name == "ltx2" and not args.full_ltx2:
            mode = "Diffusers pipeline (optional standalone checkpoints excluded)"
        print(f"  {model.repo_id} -> {destination} [{mode}]")

    if args.dry_run:
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError:
        print(
            "huggingface_hub is required. Install it with: "
            "python -m pip install -U huggingface_hub",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, Exception]] = []
    for model in models:
        destination = output_dir / model.directory_name
        ignore_patterns = list(model.ignore_patterns)
        if model.name == "ltx2" and args.full_ltx2:
            ignore_patterns = []

        print(f"\nDownloading {model.repo_id} ...", flush=True)
        try:
            snapshot_download(
                repo_id=model.repo_id,
                local_dir=destination,
                ignore_patterns=ignore_patterns or None,
                max_workers=args.max_workers,
                token=os.environ.get("HF_TOKEN"),
            )
        except Exception as error:  # Preserve progress and continue with other models.
            failures.append((model.repo_id, error))
            print(f"FAILED {model.repo_id}: {error}", file=sys.stderr)
            continue
        print(f"Completed: {destination}")

    if failures:
        print("\nOne or more downloads failed:", file=sys.stderr)
        for repo_id, error in failures:
            print(f"  {repo_id}: {error}", file=sys.stderr)
        print(
            "Partial downloads are retained and will resume on the next run. "
            "For gated repositories, set HF_TOKEN or run `hf auth login`.",
            file=sys.stderr,
        )
        return 1

    print("\nAll selected models downloaded successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
