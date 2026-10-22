#!/usr/bin/env bash
set -euo pipefail
export PIP_TRUSTED_HOST="resource.flagos.net"

adapter_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$adapter_source/../../.." && pwd)
packages=${1:-${FLAGGEMS_PACKAGES:-"$repo_root/../flaggems-packages"}}
environment="$repo_root/build/conv3d_flaggems-venv"
# FCONV_PYTHON selects the runtime interpreter, which may not exist until setup finishes.
python=python3

if [[ $# -gt 1 || ! -d "$packages" ]]; then
    echo "Usage: bash $0 [downloaded packages directory]" >&2
    echo "Download packages first; see $repo_root/README.md (FlagGems)." >&2
    exit 1
fi
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    echo "Source your CANN set_env.sh before installing FlagGems." >&2
    exit 1
fi
# Reuse the machine's working PyTorch/NPU stack instead of downloading another.
"$python" -c 'import torch, torch_npu; assert torch.npu.is_available(), "No Ascend NPU available"'
"$python" -m venv --system-site-packages "$environment"
python="$environment/bin/python"
"$python" - <<'PY' > "$environment/constraints.txt"
from importlib.metadata import version
for package in ("torch", "torch-npu", "numpy"):
    print(f"{package}=={version(package)}")
PY
# Ascend Triton 3.5 compiler wheel available from the FlagOS Ascend index.
# Install prebuilt packages; the actual Conv3D kernels compile during warm-up.
"$python" -m pip install --no-index --find-links "$packages" \
    --constraint "$environment/constraints.txt" \
    flag_gems 'flagtree==0.7.1a1+ascend3.5' decorator attrs psutil 'cann-shmem==1.6.0'

"$python" - <<'PY'
import torch
import torch_npu
import flag_gems

if flag_gems.vendor_name != "ascend":
    raise RuntimeError(f"Expected Ascend backend; got {flag_gems.vendor_name!r}")
with torch.inference_mode():
    x = torch.zeros((1, 16, 4, 8, 8), device="npu", dtype=torch.bfloat16)
    w = torch.zeros((16, 16, 3, 3, 3), device="npu", dtype=torch.bfloat16)
    bias = torch.zeros(16, device="npu", dtype=torch.bfloat16)
    for _ in range(2):
        result = flag_gems.conv3d(x, w, bias=bias, stride=1, padding=0, dilation=1, groups=1)
        torch.npu.synchronize()
    if tuple(result.shape) != (1, 16, 2, 6, 6):
        raise RuntimeError("Unexpected Conv3D output shape")
print("FlagGems installed; BF16 Conv3D warm-up complete.")
PY
printf '\nRun this in your shell to enable this environment:\nexport FCONV_PYTHON=%q\n' "$python"
