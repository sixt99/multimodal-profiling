"""Auto-enable Fconv when this directory is prepended to PYTHONPATH."""

import os


if os.getenv("FCONV_ENABLE", "1").lower() not in {"", "0", "false", "no", "off"}:
    # Initialize TorchNPU before loading the custom NPU extension.
    import torch_npu  # noqa: F401

    from fconv_npu import enable_conv3d_patch

    enable_conv3d_patch()
