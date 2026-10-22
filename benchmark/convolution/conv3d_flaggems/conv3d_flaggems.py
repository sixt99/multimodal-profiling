"""Private helper for the convolution benchmark; uses the unmodified FlagGems operator."""
import ctypes
import math
import os
import signal
import sys


def error_statistics(actual, reference, chunk_size=1 << 20):
    """Population statistics in FP64, bounded scratch memory for large outputs."""
    import torch

    count, bad, mean, m2 = 0, 0, 0.0, 0.0
    for start in range(0, actual.numel(), chunk_size):
        a = actual[start:start + chunk_size].double()
        b = reference[start:start + chunk_size].double()
        finite = torch.isfinite(a) & torch.isfinite(b)
        bad += int((~finite).sum())
        errors = (a[finite] - b[finite]).abs()
        n = errors.numel()
        if n:
            part_var, part_mean = torch.var_mean(errors, correction=0)
            delta = float(part_mean) - mean
            m2 += float(part_var) * n + delta * delta * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
    if bad:
        return bad, math.inf, math.inf
    return 0, mean, max(0.0, m2 / count) if count else 0.0


def main(args):
    # Terminate this helper if the sweep kills its C++ parent.
    parent = os.getppid()
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError("Cannot bind FlagGems lifetime to the test process")
    import torch
    import torch_npu  # noqa: F401
    import flag_gems

    if flag_gems.vendor_name != "ascend":
        raise RuntimeError(f"FlagGems selected {flag_gems.vendor_name!r}; expected the Ascend backend")

    dtype_name, has_bias, matching_bias, reference_ms = args[:4]
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    fds = list(map(int, args[4:7]))
    dims = list(map(int, args[7:]))
    x_shape, w_shape, y_shape = dims[:5], dims[5:10], dims[10:]
    if len(y_shape) != 5:
        raise ValueError("Expected three five-dimensional shapes")
    # memfd mappings share the original C++ bit patterns, including BF16.
    tensors = [torch.from_file(f"/proc/self/fd/{fd}", size=math.prod(shape), dtype=dtype).reshape(shape)
               for fd, shape in zip(fds, (x_shape, w_shape, y_shape))]
    torch.npu.set_device(0)
    x, w = (tensor.to("npu") for tensor in tensors[:2])
    bias = None
    if has_bias == "1":
        bias_dtype = dtype if matching_bias == "1" else torch.float32
        bias = ((torch.arange(w_shape[0], dtype=torch.float32) % 17 - 8) / 8).to(
            device="npu", dtype=bias_dtype)
    # Direct call prevents dispatcher fallback to ops-nn. Bias conversion, if
    # required by FlagGems, belongs to this backend's measured work.
    def run():
        return flag_gems.conv3d(x, w, bias=bias, stride=1, padding=0, dilation=1, groups=1)

    with torch.inference_mode():
        for _ in range(2):
            result = run()
            torch.npu.synchronize()
            del result
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        # NPU events allocate lazily on their first record. Prime both outside
        # the measured interval, as the C++ backend creates its events up front.
        start.record()
        stop.record()
        torch.npu.synchronize()
        start.record()
        result = run()
        stop.record()
        torch.npu.synchronize()
        elapsed = start.elapsed_time(stop)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("Invalid FlagGems event time")
        if list(result.shape) != y_shape or result.dtype != dtype:
            raise RuntimeError("FlagGems returned an unexpected shape or dtype")
        actual = result.cpu().reshape(-1)
    work = 2 * math.prod(y_shape) * math.prod(w_shape[1:]) / 1e12
    bad, mean, variance = error_statistics(actual, tensors[2].reshape(-1))
    print(f"  * conv3d_flaggems time: {elapsed:.10g} ms")
    print(f"  * conv3d_flaggems TFLOP/s: {work / elapsed * 1000:.10g} TFLOP/s")
    print(f"  * conv3d_flaggems speedup over conv3d_ops_nn: {float(reference_ms) / elapsed:.10g}x")
    print(f"  * conv3d_flaggems error statistics: elements={actual.numel()}, nonfinite errors={bad}, "
          f"mean abs error={mean:.10g}, variance abs error={variance:.10g}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as error:
        print(f"  * conv3d_flaggems execution error: {error}", flush=True)
        sys.exit(1)
