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

if enabled == "1" and not is_benchmark_driver:
    try:
        # Initialize TorchNPU before loading the custom NPU extension.
        import torch_npu  # noqa: F401

        from fconv_npu import enable_conv3d_patch

        enable_conv3d_patch()
    except Exception as error:
        # Python swallows ordinary sitecustomize exceptions and runs the script.
        # Exit explicitly so a broken bridge cannot produce a native benchmark.
        sys.exit(f"Cannot enable Fconv: {error}")
