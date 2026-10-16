#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import (
    add_native_arguments, analysis_roots, discover_files,
    experiments_dir as default_experiments_dir,
)


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Print one summary line for every recorded experiment."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=None,
        help="Defaults to experiments_<commit_label>. Fconv directory searched recursively for run.json files.",
    )
    add_native_arguments(parser)
    return parser.parse_args()


def fconv_mode(manifest: dict[str, object]) -> str:
    fconv = manifest.get("fconv")
    value = fconv.get("FCONV_ENABLE") if isinstance(fconv, dict) else None
    return "Fconv" if str(value).strip().casefold() in {"1", "true", "yes", "on"} else "native"


def profiler_mode(manifest: dict[str, object]) -> str:
    if manifest.get("msprof_enabled"):
        return "msprof"
    if manifest.get("torch_profiler_enabled"):
        return "torch-profiler"
    return "unprofiled"


def value(parameters: dict[str, object], name: str) -> object:
    item = parameters.get(name)
    return "?" if item is None else item


def summarize(manifest_path: Path, manifest: dict[str, object]) -> str:
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        parameters = {}

    model = Path(str(value(parameters, "model"))).name
    output_exists = any(manifest_path.parent.glob("*.mp4"))

    return " | ".join(
        (
            str(manifest_path.parent),
            f"status={manifest.get('status', '?')}",
            f"mode={fconv_mode(manifest)}",
            f"profiler={profiler_mode(manifest)}",
            f"model={model}",
            f"resolution={value(parameters, 'height')}x{value(parameters, 'width')}",
            f"frames={value(parameters, 'num_frames')}",
            f"steps={value(parameters, 'num_inference_steps')}",
            f"fps={value(parameters, 'fps')}",
            f"seed={value(parameters, 'seed')}",
            f"repetition={parameters.get('repetition', 1)}",
            f"mp4={'yes' if output_exists else 'no'}",
        )
    )


def main() -> int:
    args = parse_args()
    experiments_dir = (args.experiments_dir or default_experiments_dir()).expanduser().resolve()
    try:
        roots = analysis_roots(experiments_dir, args.native_experiments_dir, include_native=not args.no_native)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2

    found = 0
    for manifest_path in discover_files(roots, "run.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Skipping {manifest_path}: {error}", file=sys.stderr)
            continue
        if not isinstance(manifest, dict):
            print(f"Skipping {manifest_path}: manifest is not a JSON object", file=sys.stderr)
            continue
        print(summarize(manifest_path, manifest))
        found += 1

    if found == 0:
        print(f"No run.json files found under {experiments_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
