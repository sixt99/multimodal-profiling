#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the HunyuanVideo 1.5 I2V benchmark.")
    parser.add_argument("--msprof", action="store_true", help="Profile the run with msprof.")
    parser.add_argument("--run-manifest", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.run_manifest:
        saved_run = json.loads(Path(args.run_manifest).read_text(encoding="utf-8"))
        saved_environment = os.environ.copy()
        for name in saved_run.get("unset_environment", []):
            saved_environment.pop(name, None)
        saved_environment.update(saved_run["environment"])
        os.chdir(saved_run["working_directory"])
        os.execvpe(saved_run["inference_command"][0], saved_run["inference_command"], saved_environment)

    repo_dir = Path(__file__).resolve().parent.parent
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    run_dir = repo_dir / "results" / timestamp
    output_path = run_dir / "output.mp4"
    manifest_path = run_dir / "run.json"

    run_dir.mkdir(parents=True)

    environment = {
        "ASCEND_RT_VISIBLE_DEVICES": "4",
    }
    unset_environment = []
    if args.msprof:
        unset_environment.append("VLLM_TORCH_PROFILER_DIR")
    else:
        environment["VLLM_TORCH_PROFILER_DIR"] = str(run_dir)

    inference_command = [
        "python",
        "/vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py",
        "--model",
        "/data/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled/",
        "--image",
        "media/shanghai.png",
        "--prompt",
        "Make Xi Jinping appear in the image",
        "--num-inference-steps",
        "12",
        "--vae-use-tiling",
        "--enable-cpu-offload",
        "--num-frames",
        "121",
        "--frame-rate",
        "24",
        "--output",
        str(output_path),
    ]

    command = inference_command
    if args.msprof:
        msprof_application = subprocess.list2cmdline(
            [sys.executable, str(Path(__file__).resolve()), "--run-manifest", str(manifest_path)]
        )
        command = [
            "msprof",
            f"--output={run_dir}",
            f"--application={msprof_application}",
        ]

    manifest = {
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
