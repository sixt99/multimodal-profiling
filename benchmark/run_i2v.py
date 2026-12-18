#!/usr/bin/env python3

import argparse
import errno
import fnmatch
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from artifact.hpdc2027.paths import run_experiments_dir as default_experiments_dir


SKIPPED_EXISTING_RETURN_CODE = 3
FCONV_ENVIRONMENT_NAMES = (
    "FCONV_ENABLE",
    "FCONV_LOG_SHAPES",
    "FCONV_STRICT_SHAPES",
    "FCONV_OPAPI_LIBRARY",
    "FCONV_GIT_COMMIT",
    "PYTORCH_NPU_ALLOC_CONF",
)
VAE_DTYPE_DEFAULT = "fp32"
VAE_DTYPES = {"fp32", "bf16"}
IDENTITY_PARAMETER_NAMES = (
    "model",
    "model_class_name",
    "runner",
    "image",
    "prompt",
    "negative_prompt",
    "extra_body",
    "height",
    "width",
    "num_frames",
    "num_inference_steps",
    "guidance_scale",
    "guidance_scale_high",
    "flow_shift",
    "boundary_ratio",
    "fps",
    "seed",
    "vae_use_tiling",
    "enable_cpu_offload",
    "repetition",
)


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description="Run one image-to-video benchmark."
    )
    parser.add_argument("--model", help="Local image-to-video model directory.")
    parser.add_argument(
        "--model-class-name",
        help="Explicit vLLM-Omni diffusion pipeline class for this model.",
    )
    parser.add_argument("--runner", help="vLLM-Omni image-to-video Python entry point.")
    parser.add_argument("--image", help="Input image path.")
    parser.add_argument("--prompt", help="Text prompt used to condition generation.")
    parser.add_argument("--negative-prompt", help="Optional negative prompt.")
    parser.add_argument(
        "--extra-body",
        help="Optional JSON object with model-specific generation parameters.",
    )
    parser.add_argument("--height", type=int, help="Output video height.")
    parser.add_argument("--width", type=int, help="Output video width.")
    parser.add_argument("--num-frames", type=int, help="Number of generated video frames.")
    parser.add_argument(
        "--num-inference-steps", type=int, help="Number of diffusion inference steps."
    )
    parser.add_argument("--guidance-scale", type=float, help="CFG guidance scale.")
    parser.add_argument(
        "--guidance-scale-high",
        type=float,
        help="High-noise CFG guidance scale for two-stage MoE models.",
    )
    parser.add_argument("--flow-shift", type=float, help="Flow-matching scheduler shift.")
    parser.add_argument(
        "--boundary-ratio",
        type=float,
        help="Noise-stage boundary ratio for two-stage MoE models.",
    )
    parser.add_argument("--fps", type=int, help="Output video frames per second.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--vae-use-tiling", action="store_true")
    parser.add_argument("--enable-cpu-offload", action="store_true")
    profiler = parser.add_mutually_exclusive_group()
    profiler.add_argument(
        "--msprof", action="store_true", help="Profile the run with msprof."
    )
    profiler.add_argument(
        "--torch-profiler",
        action="store_true",
        help="Enable the vLLM-Omni Torch profiler for this run.",
    )
    parser.add_argument(
        "--keep-msprof-output",
        action="store_true",
        help="Preserve the complete msprof output instead of retaining only op_summary CSV files.",
    )
    parser.add_argument(
        "--repetition",
        type=int,
        default=1,
        help="One-based repetition index used to distinguish repeated experiments.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip when an equivalent completed run.json already exists.",
    )
    parser.add_argument("--run-manifest", help=argparse.SUPPRESS)
    parser.add_argument(
        "--remove-incomplete", action="store_true",
        help="Remove newly finished runs missing run.json, output.mp4, or (with --msprof) op_summary CSVs.",
    )
    parser.add_argument(
        "--experiments-dir", type=Path,
        help="Override the default artifact/hpdc2027/experiments_conv3d_ops_nn_inference (FCONV_ENABLE=0) or artifact/hpdc2027/experiments_<commit_label>_inference directory.",
    )
    return parser, parser.parse_args()


def replay_manifest(manifest_path: str) -> None:
    saved_run = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    saved_environment = os.environ.copy()
    for name in saved_run.get("unset_environment", []):
        saved_environment.pop(name, None)
    saved_environment.update(saved_run["environment"])
    # Legacy manifests predate this field but were created with the FP32 VAE
    # loader. Do not let a caller's BF16 environment silently change a replay.
    recorded_environment = saved_run.get("environment")
    recorded_vae_dtype = (
        recorded_environment.get("VAE_DTYPE")
        if isinstance(recorded_environment, dict) else None
    )
    saved_environment["VAE_DTYPE"] = str(normalize_vae_dtype(recorded_vae_dtype))
    # msprof runs with the bridge disabled; restore the recorded mode only
    # when exec starts the actual inference application.
    saved_environment["FCONV_ENABLE"] = str(
        normalize_fconv_environment(saved_run.get("fconv"))["FCONV_ENABLE"]
    )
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


def normalize_fconv_environment(fconv: object) -> dict[str, object]:
    values = fconv if isinstance(fconv, dict) else {}
    normalized = {name: values.get(name) for name in FCONV_ENVIRONMENT_NAMES}

    # An unset FCONV_ENABLE and FCONV_ENABLE=0 select the same conv3d_ops_nn path.
    enabled = normalized["FCONV_ENABLE"]
    enabled_text = str(enabled).strip() if enabled is not None else ""
    if enabled_text in {"", "0"}:
        normalized["FCONV_ENABLE"] = "0"
        # Fconv build/options do not affect conv3d_ops_nn inference; retain allocator settings.
        for name in FCONV_ENVIRONMENT_NAMES:
            if name.startswith("FCONV_") and name != "FCONV_ENABLE":
                normalized[name] = None
    elif enabled_text == "1":
        normalized["FCONV_ENABLE"] = "1"
    else:
        normalized["FCONV_ENABLE"] = enabled
    return normalized


def normalize_vae_dtype(value: object) -> object:
    """Treat legacy manifests and an unset environment as the FP32 default."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return VAE_DTYPE_DEFAULT
    return value.strip().lower() if isinstance(value, str) else value


def experiment_identity(
    *,
    parameters: dict[str, object],
    msprof_enabled: bool,
    torch_profiler_enabled: bool,
    fconv_environment: object,
    vae_dtype: object = None,
) -> dict[str, object]:
    identity_parameters = {
        name: parameters.get(name) for name in IDENTITY_PARAMETER_NAMES
    }
    # Manifests created before repetition was recorded represent repetition 1.
    if identity_parameters["repetition"] is None:
        identity_parameters["repetition"] = 1
    return {
        "parameters": identity_parameters,
        "msprof_enabled": bool(msprof_enabled),
        "torch_profiler_enabled": bool(torch_profiler_enabled),
        "fconv": normalize_fconv_environment(fconv_environment),
        "vae_dtype": normalize_vae_dtype(vae_dtype),
    }


def find_completed_run(
    experiments_dir: Path, identity: dict[str, object]
) -> Path | None:
    if not experiments_dir.is_dir():
        return None

    for manifest_path in sorted(experiments_dir.rglob("run.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict) or manifest.get("status") != "completed":
            continue
        if missing_run_artifacts(manifest_path.parent, msprof=bool(manifest.get("msprof_enabled"))):
            continue
        parameters = manifest.get("parameters")
        if not isinstance(parameters, dict):
            continue
        existing_identity = experiment_identity(
            parameters=parameters,
            msprof_enabled=bool(manifest.get("msprof_enabled")),
            torch_profiler_enabled=bool(manifest.get("torch_profiler_enabled")),
            fconv_environment=manifest.get("fconv"),
            vae_dtype=(manifest.get("environment") or {}).get("VAE_DTYPE")
            if isinstance(manifest.get("environment"), dict) else None,
        )
        if existing_identity == identity:
            return manifest_path
    return None


def missing_run_artifacts(run_dir: Path, *, msprof: bool) -> list[str]:
    missing = [name for name in ("run.json", "output.mp4") if not (run_dir / name).is_file()]
    if msprof and not any(path.is_file() for path in run_dir.rglob("op_summary*.csv")):
        missing.append("op_summary*.csv")
    return missing


def remove_incomplete_run(run_dir: Path, *, msprof: bool) -> bool:
    missing = missing_run_artifacts(run_dir, msprof=msprof)
    if not missing:
        return False
    print(f"Removing incomplete experiment {run_dir}: missing {', '.join(missing)}", file=sys.stderr, flush=True)
    shutil.rmtree(run_dir)
    return True


def collect_hardware_metadata() -> dict[str, object]:
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    metadata: dict[str, object] = {
        "ASCEND_RT_VISIBLE_DEVICES": visible_devices,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }

    npu_smi = shutil.which("npu-smi")
    if npu_smi is None:
        metadata["npu_smi_error"] = "npu-smi was not found on PATH"
        return metadata

    try:
        completed = subprocess.run(
            [npu_smi, "info"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        metadata["npu_smi_error"] = str(error)
        return metadata

    output = completed.stdout.strip()
    if completed.returncode != 0:
        error = completed.stderr.strip() or f"npu-smi exited with code {completed.returncode}"
        metadata["npu_smi_error"] = error
        return metadata

    version_match = re.search(r"npu-smi\s+(\S+)\s+Version:\s+(\S+)", output)
    if version_match:
        metadata["npu_smi_version"] = version_match.group(2)

    return metadata


def terminate_process_group(process_group: int, timeout: float = 5.0) -> None:
    """Terminate descendants left behind after the inference command exits."""
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.killpg(process_group, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)

    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        pass


def clean_msprof_output(run_dir: Path) -> tuple[int, int]:
    """Keep only op_summary CSVs below every PROF_* directory in a run."""
    deleted = 0
    preserved = 0

    for profiler_dir in sorted(run_dir.glob("PROF_*")):
        if not profiler_dir.is_dir():
            continue

        for current_dir, directory_names, file_names in os.walk(
            profiler_dir, topdown=False, followlinks=False
        ):
            current_path = Path(current_dir)
            for file_name in file_names:
                path = current_path / file_name
                if (
                    not path.is_symlink()
                    and path.is_file()
                    and fnmatch.fnmatchcase(file_name, "op_summary*.csv")
                ):
                    preserved += 1
                    continue
                path.unlink()
                deleted += 1

            for directory_name in directory_names:
                path = current_path / directory_name
                if path.is_symlink():
                    path.unlink()
                    deleted += 1
                    continue
                try:
                    path.rmdir()
                    deleted += 1
                except OSError as error:
                    if error.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                        raise

    return deleted, preserved


def main() -> int:
    parser, args = parse_args()

    if args.run_manifest:
        replay_manifest(args.run_manifest)

    required = {
        "--model": args.model,
        "--runner": args.runner,
        "--image": args.image,
        "--prompt": args.prompt,
        "--height": args.height,
        "--width": args.width,
        "--num-frames": args.num_frames,
        "--num-inference-steps": args.num_inference_steps,
        "--fps": args.fps,
        "--seed": args.seed,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")

    if args.height <= 0 or args.width <= 0:
        parser.error("--height and --width must be positive")
    if args.num_frames <= 0 or args.num_inference_steps <= 0:
        parser.error("--num-frames and --num-inference-steps must be positive")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.repetition <= 0:
        parser.error("--repetition must be positive")
    if args.keep_msprof_output and not args.msprof:
        parser.error("--keep-msprof-output requires --msprof")

    for name in (
        "FCONV_ENABLE",
        "FCONV_REPORT_AT_EXIT",
        "FCONV_LOG_SHAPES",
        "FCONV_STRICT_SHAPES",
    ):
        value = os.environ.get(name)
        if value is not None and value not in {"0", "1"}:
            parser.error(f"{name} must be 0 or 1, got: {value}")

    vae_dtype = normalize_vae_dtype(os.environ.get("VAE_DTYPE"))
    if vae_dtype not in VAE_DTYPES:
        parser.error(f"VAE_DTYPE must be fp32 or bf16, got: {vae_dtype}")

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

    fconv_environment = {
        name: os.environ.get(name) for name in FCONV_ENVIRONMENT_NAMES
    }
    if normalize_fconv_environment(fconv_environment)["FCONV_ENABLE"] != "1":
        fconv_environment.pop("FCONV_GIT_COMMIT", None)

    parameters: dict[str, object] = {
        "model": str(model_path),
        "model_class_name": args.model_class_name,
        "runner": str(runner_path),
        "image": str(image_path),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "extra_body": args.extra_body,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "guidance_scale_high": args.guidance_scale_high,
        "flow_shift": args.flow_shift,
        "boundary_ratio": args.boundary_ratio,
        "fps": args.fps,
        "seed": args.seed,
        "vae_use_tiling": args.vae_use_tiling,
        "enable_cpu_offload": args.enable_cpu_offload,
        "keep_msprof_output": args.keep_msprof_output,
        "repetition": args.repetition,
    }
    identity = experiment_identity(
        parameters=parameters,
        msprof_enabled=args.msprof,
        torch_profiler_enabled=args.torch_profiler,
        fconv_environment=fconv_environment,
        vae_dtype=vae_dtype,
    )
    experiments_path = (
        args.experiments_dir.expanduser().resolve()
        if args.experiments_dir else default_experiments_dir()
    )
    # A previously cleaned run cannot satisfy a request for the complete
    # profiler artifact set, so preservation requests always execute.
    if args.skip_existing and not args.keep_msprof_output:
        existing_manifest = find_completed_run(experiments_path, identity)
        if existing_manifest is not None:
            print(f"Skipping existing completed experiment: {existing_manifest.parent}")
            return SKIPPED_EXISTING_RETURN_CODE

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    run_dir = experiments_path / timestamp
    output_path = run_dir / "output.mp4"
    manifest_path = run_dir / "run.json"
    run_dir.mkdir(parents=True, exist_ok=False)
    hardware = collect_hardware_metadata()

    environment: dict[str, str] = {}
    # Record the effective default explicitly so future pairing is unambiguous.
    environment["VAE_DTYPE"] = str(vae_dtype)
    unset_environment = ["VLLM_TORCH_PROFILER_DIR"]
    if args.torch_profiler:
        unset_environment.clear()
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
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--num-frames",
        str(args.num_frames),
        "--fps",
        str(args.fps),
        "--seed",
        str(args.seed),
        "--output",
        str(output_path),
    ]
    if args.guidance_scale is not None:
        inference_command.extend(["--guidance-scale", str(args.guidance_scale)])
    if args.model_class_name is not None:
        inference_command.extend(["--model-class-name", args.model_class_name])
    if args.negative_prompt is not None:
        inference_command.extend(["--negative-prompt", args.negative_prompt])
    if args.extra_body is not None:
        inference_command.extend(["--extra-body", args.extra_body])
    if args.guidance_scale_high is not None:
        inference_command.extend(
            ["--guidance-scale-high", str(args.guidance_scale_high)]
        )
    if args.flow_shift is not None:
        inference_command.extend(["--flow-shift", str(args.flow_shift)])
    if args.boundary_ratio is not None:
        inference_command.extend(["--boundary-ratio", str(args.boundary_ratio)])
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
        "timestamp_utc": timestamp,
        "working_directory": str(repo_dir),
        "msprof_enabled": args.msprof,
        "torch_profiler_enabled": args.torch_profiler,
        "hardware": hardware,
        "fconv": fconv_environment,
        "environment": environment,
        "unset_environment": unset_environment,
        "parameters": parameters,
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
    if args.msprof:
        # Profiler collection/export Python helpers must not initialize TorchNPU.
        process_environment["FCONV_ENABLE"] = "0"

    print(f"Run directory: {run_dir}")
    print(f"Command: {shlex.join(command)}")
    try:
        process = subprocess.Popen(
            command,
            cwd=repo_dir,
            env=process_environment,
            start_new_session=True,
        )
    except OSError as error:
        manifest.update(status="failed", return_code=2, error=str(error))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Could not start inference: {error}", file=sys.stderr)
        return 2
    try:
        return_code = process.wait()
    except BaseException:
        terminate_process_group(process.pid)
        raise
    finally:
        if process.poll() is not None:
            terminate_process_group(process.pid)

    if args.msprof and not args.keep_msprof_output:
        deleted, preserved = clean_msprof_output(run_dir)
        print(
            "Cleaned msprof output: "
            f"deleted {deleted} entries; preserved {preserved} op_summary CSV(s)."
        )
    elif args.msprof:
        print(f"Kept complete msprof output in: {run_dir}")

    manifest["status"] = "completed" if return_code == 0 else "failed"
    manifest["return_code"] = return_code
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.remove_incomplete and remove_incomplete_run(run_dir, msprof=args.msprof):
        return 1
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
