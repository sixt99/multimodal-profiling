#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_MODEL = (
    "/home/d00832329/weights/longliverag2-bf16/"
    "Wan2.2-TI2V-5B-Diffusers"
)
DEFAULT_RUNNER = (
    "/opt/vllm-omni/examples/offline_inference/"
    "image_to_video/image_to_video.py"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and profile the Wan2.2 TI2V 5B image-to-video benchmark."
    )
    parser.add_argument("--msprof", action="store_true", help="Profile the run with msprof.")
    parser.add_argument(
        "--model",
        default=os.environ.get("WAN_MODEL_PATH", DEFAULT_MODEL),
        help="Local Wan model directory (default: %(default)s).",
    )
    parser.add_argument(
        "--runner",
        default=os.environ.get("VLLM_OMNI_I2V_RUNNER", DEFAULT_RUNNER),
        help="vLLM-Omni image-to-video entry point (default: %(default)s).",
    )
    parser.add_argument("--image", default="media/shanghai.png", help="Input image path.")
    parser.add_argument(
        "--prompt",
        default="Show the scene coming to life with natural, cinematic motion.",
        help="Text prompt used to condition video generation.",
    )
    parser.add_argument("--devices", default="0,1,2", help="ASCEND_RT_VISIBLE_DEVICES value.")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--guidance-scale", type=float, default=8.0)
    parser.add_argument("--num-inference-steps", type=int, default=40)
    parser.add_argument("--flow-shift", type=float, default=12.0)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--output",
        help="Output MP4 path. By default it is written to the timestamped run directory.",
    )
    parser.add_argument("--run-manifest", help=argparse.SUPPRESS)
    return parser.parse_args()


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


def resolve_input(path: str, repo_dir: Path) -> Path:
    input_path = Path(path).expanduser()
    if not input_path.is_absolute():
        input_path = repo_dir / input_path
    return input_path.resolve()


def main() -> int:
    args = parse_args()

    if args.run_manifest:
        replay_manifest(args.run_manifest)

    repo_dir = Path(__file__).resolve().parent.parent
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    run_dir = repo_dir / "results" / f"wan_i2v_{timestamp}"
    output_path = Path(args.output).expanduser() if args.output else run_dir / "output.mp4"
    if not output_path.is_absolute():
        output_path = repo_dir / output_path
    output_path = output_path.resolve()
    manifest_path = run_dir / "run.json"

    model_path = resolve_input(args.model, repo_dir)
    image_path = resolve_input(args.image, repo_dir)
    runner_path = resolve_input(args.runner, repo_dir)

    missing = [
        ("model directory", model_path, model_path.is_dir()),
        ("input image", image_path, image_path.is_file()),
        ("vLLM-Omni runner", runner_path, runner_path.is_file()),
    ]
    errors = [f"Missing {kind}: {path}" for kind, path, exists in missing if not exists]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2

    run_dir.mkdir(parents=True, exist_ok=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    environment = {"ASCEND_RT_VISIBLE_DEVICES": args.devices}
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
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num-frames",
        str(args.num_frames),
        "--guidance-scale",
        str(args.guidance_scale),
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--flow-shift",
        str(args.flow_shift),
        "--fps",
        str(args.fps),
        "--output",
        str(output_path),
    ]

    command = inference_command
    if args.msprof:
        msprof_application = shlex.join(
            [sys.executable, str(Path(__file__).resolve()), "--run-manifest", str(manifest_path)]
        )
        command = ["msprof", f"--output={run_dir}", f"--application={msprof_application}"]

    manifest = {
        "model": "Wan2.2-TI2V-5B-Diffusers",
        "timestamp_utc": timestamp,
        "working_directory": str(repo_dir),
        "msprof_enabled": args.msprof,
        "environment": environment,
        "unset_environment": unset_environment,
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
