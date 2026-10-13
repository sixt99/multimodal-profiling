"""Auto-enable Fconv when this directory is prepended to PYTHONPATH."""

import os


enabled = os.getenv("FCONV_ENABLE", "1")
if enabled not in {"0", "1"}:
    raise RuntimeError(f"FCONV_ENABLE must be 0 or 1, got: {enabled}")

if enabled == "1":
    # Initialize TorchNPU before loading the custom NPU extension.
    import torch_npu  # noqa: F401

    from fconv_npu import enable_conv3d_patch

    enable_conv3d_patch()
