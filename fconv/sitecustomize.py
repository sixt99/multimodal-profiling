"""Auto-enable Fconv when this directory is prepended to PYTHONPATH."""

import os
import sys


enabled = os.getenv("FCONV_ENABLE", "1")
if enabled not in {"0", "1"}:
    sys.exit(f"FCONV_ENABLE must be 0 or 1, got: {enabled}")

# The benchmark driver checks manifests before spawning the inference process.
# Avoid importing TorchNPU here so skipped experiments remain inexpensive; the
# child runner is a new Python process and receives the patch normally.
is_benchmark_driver = os.path.basename(sys.argv[0]) == "run_i2v.py"

# These Python infrastructure processes inherit PYTHONPATH but do not run
# inference. Initializing TorchNPU here can leave signal handlers that the
# forkserver cannot restore in its children. Do not change signal handling.
is_multiprocessing_helper = sys.argv[0] == "-c" and any(
    argument.startswith((
        "from multiprocessing.forkserver import main",
        "from multiprocessing.resource_tracker import main",
    ))
    for argument in getattr(sys, "orig_argv", ())
)

if enabled == "1" and not is_benchmark_driver and not is_multiprocessing_helper:
    try:
        # Forkserver normally preloads __main__, which reimports the inference
        # script and its accelerator dependencies before saving signal handlers.
        # Keep the server clean; child processes still import their main module
        # during normal multiprocessing preparation.
        import multiprocessing

        multiprocessing.set_forkserver_preload([])

        # Initialize TorchNPU before loading the custom NPU extension.
        import torch_npu  # noqa: F401

        from fconv_npu import enable_conv3d_patch

        enable_conv3d_patch()
    except Exception as error:
        # Python swallows ordinary sitecustomize exceptions and runs the script.
        # Exit explicitly so a broken bridge cannot produce a conv3d_ops_nn benchmark.
        sys.exit(f"Cannot enable Fconv: {error}")
