#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description="Run one HunyuanVideo 1.5 image-to-video benchmark."
    )
    parser.add_argument("--model", help="Local Hunyuan model directory.")
    parser.add_argument("--runner", help="vLLM-Omni image-to-video Python entry point.")
    parser.add_argument("--image", help="Input image path.")
    parser.add_argument("--prompt", help="Text prompt used to condition generation.")
    parser.add_argument("--num-frames", type=int, help="Number of generated video frames.")
    parser.add_argument(
        "--num-inference-steps", type=int, help="Number of diffusion inference steps."
    )
    parser.add_argument("--frame-rate", type=float, help="Generation frame rate.")
    parser.add_argument("--fps", type=int, help="Output video frames per second.")
    parser.add_argument(
        "--run-name", help="Readable result name, such as frames-121_steps-12."
    )
    parser.add_argument("--vae-use-tiling", action="store_true")
    parser.add_argument("--enable-cpu-offload", action="store_true")
    parser.add_argument("--msprof", action="store_true", help="Profile the run with msprof.")
    parser.add_argument("--run-manifest", help=argparse.SUPPRESS)
    return parser, parser.parse_args()


def replay_manifest(manifest_path: str) -> None:
    saved_run = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    saved_environment = os.environ.copy()
    for name in saved_run.get("unset_environment", []):
        saved_environment.pop(name, None)
    saved_environment.update(saved_run["environment"])
    os.chdir(saved_run["working_directory"])
    os.execvpe(
        saved_run["inference_command"][0],
        saved_run["inference_command"],
        saved_environment,
    )


def resolve_path(path: str, repo_dir: Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = repo_dir / resolved
    return resolved.resolve()


def main() -> int:
    parser, args = parse_args()

    if args.run_manifest:
        replay_manifest(args.run_manifest)

    required = {
        "--model": args.model,
        "--runner": args.runner,
        "--image": args.image,
        "--prompt": args.prompt,
        "--num-frames": args.num_frames,
        "--num-inference-steps": args.num_inference_steps,
        "--frame-rate": args.frame_rate,
        "--fps": args.fps,
        "--run-name": args.run_name,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")

    if args.num_frames <= 0 or args.num_inference_steps <= 0:
        parser.error("--num-frames and --num-inference-steps must be positive")
    if args.frame_rate <= 0 or args.fps <= 0:
        parser.error("--frame-rate and --fps must be positive")
    if not args.run_name or args.run_name in {".", ".."} or Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a single non-empty directory name")

    repo_dir = Path(__file__).resolve().parent.parent
    model_path = resolve_path(args.model, repo_dir)
    runner_path = resolve_path(args.runner, repo_dir)
    image_path = resolve_path(args.image, repo_dir)

    missing_paths = [
        f"Missing model directory: {model_path}" if not model_path.is_dir() else None,
        f"Missing runner: {runner_path}" if not runner_path.is_file() else None,
        f"Missing image: {image_path}" if not image_path.is_file() else None,
    ]
    errors = [error for error in missing_paths if error]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    run_dir = repo_dir / "results" / f"{args.run_name}_{timestamp}"
    output_path = run_dir / "output.mp4"
    manifest_path = run_dir / "run.json"
    run_dir.mkdir(parents=True, exist_ok=False)

    environment: dict[str, str] = {}
    unset_environment: list[str] = []
    if args.msprof:
        unset_environment.append("VLLM_TORCH_PROFILER_DIR")
    else:
        environment["VLLM_TORCH_PROFILER_DIR"] = str(run_dir)

    inference_command = [
        sys.executable,
        str(runner_path),
        "--model",
        str(model_path),
        "--image",
        str(image_path),
        "--prompt",
        args.prompt,
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--num-frames",
        str(args.num_frames),
        "--frame-rate",
        str(args.frame_rate),
        "--fps",
        str(args.fps),
        "--output",
        str(output_path),
    ]
    if args.vae_use_tiling:
        inference_command.append("--vae-use-tiling")
    if args.enable_cpu_offload:
        inference_command.append("--enable-cpu-offload")

    command = inference_command
    if args.msprof:
        msprof_application = shlex.join(
            [sys.executable, str(Path(__file__).resolve()), "--run-manifest", str(manifest_path)]
        )
        command = ["msprof", f"--output={run_dir}", f"--application={msprof_application}"]

    manifest = {
        "run_name": args.run_name,
        "timestamp_utc": timestamp,
        "working_directory": str(repo_dir),
        "msprof_enabled": args.msprof,
        "environment": environment,
        "unset_environment": unset_environment,
        "parameters": {
            "model": str(model_path),
            "runner": str(runner_path),
            "image": str(image_path),
            "prompt": args.prompt,
            "num_frames": args.num_frames,
            "num_inference_steps": args.num_inference_steps,
            "frame_rate": args.frame_rate,
            "fps": args.fps,
            "vae_use_tiling": args.vae_use_tiling,
            "enable_cpu_offload": args.enable_cpu_offload,
        },
        "inference_command": inference_command,
        "executed_command": command,
        "output": str(output_path),
        "profiler_output_directory": str(run_dir),
        "status": "running",
        "return_code": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    process_environment = os.environ.copy()
    for name in unset_environment:
        process_environment.pop(name, None)
    process_environment.update(environment)

    print(f"Run directory: {run_dir}")
    print(f"Command: {shlex.join(command)}")
    completed = subprocess.run(command, cwd=repo_dir, env=process_environment, check=False)

    manifest["status"] = "completed" if completed.returncode == 0 else "failed"
    manifest["return_code"] = completed.returncode
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
