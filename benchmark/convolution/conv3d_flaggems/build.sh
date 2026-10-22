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
# Reuse the vendor compiler when available; vanilla CUDA Triton has no cann module.
compiler=()
if ! "$python" -c 'import triton; import triton.language.extra.cann; print("Reusing Ascend Triton", triton.__version__)' 2>/dev/null; then
    echo "No importable Ascend Triton compiler; installing the downloaded FlagTree wheel."
    compiler=('flagtree==0.7.1a1+ascend3.5')
fi
# Install prebuilt packages; the actual Conv3D kernels compile during warm-up.
"$python" -m pip install --no-index --find-links "$packages" \
    --constraint "$environment/constraints.txt" \
    flag_gems "${compiler[@]}" decorator attrs psutil

# Bound the validation separately from installation. First-use compilation may
# be slow; emit Python stacks so a blocked compiler/driver call is identifiable.
timeout --signal=TERM --kill-after=5s "${FCONV_FLAGGEMS_SETUP_TIMEOUT:-180}s" "$python" - <<'PY'
import faulthandler
import time

faulthandler.enable()
faulthandler.dump_traceback_later(30, repeat=True)

def step(label, operation):
    print(f"[FlagGems setup] starting: {label}", flush=True)
    started = time.monotonic()
    result = operation()
    print(f"[FlagGems setup] completed: {label} ({time.monotonic() - started:.2f}s)", flush=True)
    return result

print("[FlagGems setup] importing torch / torch_npu", flush=True)
import torch
import torch_npu
import triton
print(f"[FlagGems setup] torch={torch.__version__}, torch_npu={torch_npu.__version__}, "
      f"triton={triton.__version__}, compiler={triton.__file__}", flush=True)

step("select NPU device 0", lambda: torch.npu.set_device(0))
# Establish native tensor execution independently of the Triton/FlagGems path.
native = step("native NPU tensor allocation", lambda: torch.ones(1, device="npu"))
step("native NPU synchronization", torch.npu.synchronize)
step("native NPU readback", lambda: native.cpu())

print("[FlagGems setup] importing flag_gems", flush=True)
import flag_gems
print(f"[FlagGems setup] backend={flag_gems.vendor_name}, "
      f"conv3d={flag_gems.conv3d.__module__}, package={flag_gems.__file__}", flush=True)

if flag_gems.vendor_name != "ascend":
    raise RuntimeError(f"Expected Ascend backend; got {flag_gems.vendor_name!r}")
with torch.inference_mode():
    x = step("BF16 input allocation", lambda: torch.ones((1, 16, 4, 8, 8), device="npu", dtype=torch.bfloat16))
    w = step("BF16 weight allocation", lambda: torch.ones((16, 16, 3, 3, 3), device="npu", dtype=torch.bfloat16))
    bias = step("BF16 bias allocation", lambda: torch.zeros(16, device="npu", dtype=torch.bfloat16))
    step("BF16 allocation synchronization", torch.npu.synchronize)
    for iteration in range(2):
        result = step(f"Conv3D call {iteration + 1} (first call may compile/autotune)",
                      lambda: flag_gems.conv3d(x, w, bias=bias, stride=1, padding=0, dilation=1, groups=1))
        step(f"Conv3D synchronization {iteration + 1}", torch.npu.synchronize)
    if tuple(result.shape) != (1, 16, 2, 6, 6):
        raise RuntimeError("Unexpected Conv3D output shape")
    actual = step("Conv3D readback", lambda: result.cpu())
    # All-one inputs/weights yield 16*3*3*3 = 432 at every output position.
    torch.testing.assert_close(actual, torch.full((1, 16, 2, 6, 6), 432,
                               dtype=torch.bfloat16), rtol=0, atol=0)
faulthandler.cancel_dump_traceback_later()
print("FlagGems installed; BF16 Conv3D warm-up and correctness check complete.", flush=True)
PY
printf '\nRun this in your shell to enable this environment:\nexport FCONV_PYTHON=%q\n' "$python"
