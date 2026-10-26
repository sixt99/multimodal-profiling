#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact_paths import add_conv3d_ops_nn_arguments, analysis_roots, discover_files, experiments_dir as default_experiments_dir
from analysis.analyse_end2end import fconv_setting, normalized_manifest


def load_manifest(run_dir: Path) -> dict[str, object]:
    manifest_path = run_dir / "run.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{run_dir} does not contain run.json") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"cannot parse {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} is not a JSON object")
    return manifest


def recorded_run_dir(manifest: dict[str, object], fallback: Path) -> Path:
    recorded = manifest.get("profiler_output_directory")
    if isinstance(recorded, str) and recorded:
        return Path(recorded)
    output = manifest.get("output")
    if isinstance(output, str) and output:
        return Path(output).parent
    return fallback


def experiment_identity(manifest: dict[str, object]) -> str | None:
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        return None
    parameters = {
        key: value
        for key, value in parameters.items()
        if value is not None
    }
    parameters.setdefault("repetition", 1)
    environment = manifest.get("environment")
    vae_dtype = environment.get("VAE_DTYPE") if isinstance(environment, dict) else None
    vae_dtype = "fp32" if vae_dtype is None or not str(vae_dtype).strip() else str(vae_dtype).strip().lower()
    return json.dumps(
        {
            "parameters": parameters,
            "msprof_enabled": bool(manifest.get("msprof_enabled")),
            "torch_profiler_enabled": bool(
                manifest.get("torch_profiler_enabled")
            ),
            "vae_dtype": vae_dtype,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print the matching run with the opposite FCONV_ENABLE setting."
    )
    parser.add_argument("run_dir", type=Path, help="Run directory containing run.json")
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        help="Fconv directory to search (default: the run's parent, or current commit for a conv3d_ops_nn run)",
    )
    add_conv3d_ops_nn_arguments(parser)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()

    try:
        manifest = load_manifest(run_dir)
        enabled = fconv_setting(manifest)
        if enabled is None:
            raise ValueError(f"{run_dir}/run.json has an unrecognized FCONV_ENABLE value")
        source = args.experiments_dir or (
            default_experiments_dir() if run_dir.parent.name == "experiments_conv3d_ops_nn" else run_dir.parent
        )
        roots = analysis_roots(source, args.conv3d_ops_nn_experiments_dir, include_conv3d_ops_nn=not args.no_conv3d_ops_nn)
        match_key = normalized_manifest(manifest, recorded_run_dir(manifest, run_dir))
        identity = experiment_identity(manifest)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2

    exact_matches: list[Path] = []
    identity_matches: list[Path] = []
    for manifest_path in discover_files(roots, "run.json"):
        candidate_dir = manifest_path.parent.resolve()
        if candidate_dir == run_dir:
            continue
        try:
            candidate = load_manifest(candidate_dir)
        except (OSError, ValueError):
            continue
        if candidate.get("status", "completed") != "completed" or candidate.get("return_code", 0) != 0:
            continue
        if fconv_setting(candidate) != 1 - enabled:
            continue
        if normalized_manifest(
            candidate, recorded_run_dir(candidate, candidate_dir)
        ) == match_key:
            exact_matches.append(candidate_dir)
        elif identity is not None and experiment_identity(candidate) == identity:
            identity_matches.append(candidate_dir)

    matches = exact_matches or identity_matches
    for match in matches:
        print(match)
    if not matches:
        print("No matching run with the opposite FCONV_ENABLE setting.", file=sys.stderr)
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
