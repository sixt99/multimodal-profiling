#!/usr/bin/env python3
"""Download the four image-to-video checkpoints used by the benchmark."""

import argparse
import os
import sys
from pathlib import Path


MODELS = {
    "wan-ti2v-5b": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "vace-1.3b": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
    "hunyuan-1.5-step-distilled": "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
    "sana-480p": "Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(os.environ.get("MODEL_DIR", "/data/weights")),
        help="Parent directory for checkpoints (default: MODEL_DIR or /data/weights).",
    )
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODELS), default=list(MODELS),
        help="Models to download (default: all four).",
    )
    parser.add_argument("--max-workers", type=int, default=8, help="Concurrent downloads per model.")
    parser.add_argument("--dry-run", action="store_true", help="Print destinations without downloading.")
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")

    root = args.output_dir.expanduser().resolve()
    downloads = {
        repo: root / repo.split("/")[-1]
        for name, repo in MODELS.items()
        if name in args.models
    }
    for repo, destination in downloads.items():
        print(f"{repo} -> {destination}", flush=True)
    if args.dry_run:
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError:
        print("Install huggingface_hub with: python -m pip install huggingface_hub", file=sys.stderr)
        return 2

    failed = False
    for repo, destination in downloads.items():
        try:
            snapshot_download(repo_id=repo, local_dir=destination, max_workers=args.max_workers)
        except Exception as error:
            print(f"Failed {repo}: {error}", file=sys.stderr)
            failed = True
        else:
            print(f"Completed: {destination}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
