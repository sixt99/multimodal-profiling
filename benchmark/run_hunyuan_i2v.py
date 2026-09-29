#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the HunyuanVideo 1.5 I2V benchmark.")
    parser.add_argument("--msprof", action="store_true", help="Profile the run with msprof.")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent.parent
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    run_dir = repo_dir / "results" / timestamp
    traces_dir = run_dir / "traces"
    output_path = run_dir / "output.mp4"
    manifest_path = run_dir / "run.json"

    run_dir.mkdir(parents=True)
    traces_dir.mkdir()

    environment = {
        "ASCEND_RT_VISIBLE_DEVICES": "0",
        "VLLM_TORCH_PROFILER_DIR": str(traces_dir / "torch"),
    }

    inference_command = [
        "python",
        "/opt/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py",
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
        command = [
            "msprof",
            f"--output={traces_dir / 'msprof'}",
            f"--application={shlex.join(inference_command)}",
        ]

    manifest = {
        "timestamp_utc": timestamp,
        "working_directory": str(repo_dir),
        "msprof_enabled": args.msprof,
        "environment": environment,
        "inference_command": inference_command,
        "executed_command": command,
        "output": str(output_path),
        "traces": str(traces_dir),
        "status": "running",
        "return_code": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    process_environment = os.environ.copy()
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
