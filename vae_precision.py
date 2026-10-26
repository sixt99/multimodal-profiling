"""Opt-in VAE precision override, shared by inference processes and workers."""

import functools
import os
from contextlib import ExitStack


def enable_worker_runtime(mode):
    """Restart the entry point with startup hooks inherited by every worker."""
    if mode == "auto":
        return
    import sys
    from pathlib import Path

    if os.environ.get("BENCHMARK_VAE_DTYPE") == mode:
        install_worker_override(mode)
        return
    root = Path(__file__).resolve().parent
    os.environ["BENCHMARK_VAE_DTYPE"] = mode
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(root / "precision_runtime"), str(root), os.environ.get("PYTHONPATH", "")]
    )
    os.execv(sys.executable, [sys.executable, *sys.argv])


def configure_vae(vae, mode):
    if mode == "auto" or getattr(vae, "_benchmark_vae_dtype", None) == mode:
        return vae
    import torch

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[mode]

    def cast(value):
        if isinstance(value, torch.Tensor):
            return value.to(dtype=dtype) if value.is_floating_point() else value
        if isinstance(value, tuple):
            return tuple(cast(item) for item in value)
        if isinstance(value, list):
            return [cast(item) for item in value]
        if isinstance(value, dict):
            return {key: cast(item) for key, item in value.items()}
        return value

    def wrap(method):
        @functools.wraps(method)
        def invoke(*args, **kwargs):
            # Pipelines may recast the VAE after construction. Reassert precision
            # at execution, without moving devices or changing integer inputs.
            floating = [p for p in vae.parameters() if p.is_floating_point()]
            buffers = [b for b in vae.buffers() if b.is_floating_point()]
            if any(tensor.dtype != dtype for tensor in (*floating, *buffers)):
                vae.to(dtype=dtype)
                floating = [p for p in vae.parameters() if p.is_floating_point()]
            if any(p.dtype != dtype for p in floating):
                raise RuntimeError(f"VAE failed to adopt requested dtype {dtype}")
            device_type = floating[0].device.type if floating else "cpu"
            # An enclosing BF16 autocast must not override an FP32 selection.
            # CPU-offload hooks can move the module inside the wrapped method.
            device_types = {device_type, "cpu", "cuda"}
            if hasattr(torch, "npu"):
                device_types.add("npu")
            with ExitStack() as contexts:
                for kind in sorted(device_types):
                    contexts.enter_context(torch.autocast(device_type=kind, enabled=False))
                result = method(*cast(args), **cast(kwargs))
            if not getattr(vae, "_benchmark_vae_logged", False):
                print(f"[VAE precision] pid={os.getpid()} {type(vae).__name__}: {dtype}", flush=True)
                report_dir = os.environ.get("BENCHMARK_VAE_REPORT_DIR")
                if report_dir:
                    import json
                    from pathlib import Path
                    report = {
                        "pid": os.getpid(), "class": type(vae).__name__,
                        "requested": mode, "parameter_dtype": str(dtype),
                    }
                    destination = Path(report_dir) / f"vae_precision_{os.getpid()}_{id(vae)}.json"
                    destination.write_text(json.dumps(report) + "\n")
                vae._benchmark_vae_logged = True
            return result
        return invoke

    for name in ("encode", "decode", "forward"):
        method = getattr(vae, name, None)
        if callable(method):
            setattr(vae, name, wrap(method))
    vae._benchmark_vae_dtype = mode
    return vae


_registration_handle = None


def install_worker_override(mode):
    """Catch VAE registration in nn.Module pipelines inside spawned workers."""
    global _registration_handle
    if mode == "auto" or _registration_handle is not None:
        return
    from torch.nn.modules.module import register_module_module_registration_hook

    def registered(parent, name, module):
        if name == "vae" and module is not None:
            configure_vae(module, mode)
        return module

    _registration_handle = register_module_module_registration_hook(registered)
