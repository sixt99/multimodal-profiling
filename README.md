# Multimodal profiling

Profile Ascend inference and compare Fconv with conv3d_ops_nn.
Run commands from this repository root.

## Setup

Use a compatible PyTorch/TorchNPU and vLLM/vLLM-Ascend/vLLM-Omni environment,
with model weights available locally. Install the helper dependencies:

```bash
python3 -m pip install -r requirements.txt
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$PWD/../ops-nn-fconv-9.1.0}"
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh" # once: build and install Fconv
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
```

Fconv must be built and installed before building the comparison executable.
`source` alone only loads its environment. See [setup instructions](../ops-nn-fconv-9.1.0/conv/fconv/pytorch/README.md).

## Inference sweeps

Edit model paths and sweep settings in `benchmark/run_i2v_sweep.sh`, then run:

```bash
FCONV_ENABLE=0 bash benchmark/run_i2v_sweep.sh
FCONV_ENABLE=1 bash benchmark/run_i2v_sweep.sh
```

Traces go to `experiments_conv3d_ops_nn/` and `experiments_<commit>/`.
Set `ASCEND_RT_VISIBLE_DEVICES` to choose the NPU (default: 0).

## Analyse traces

Replace `COMMIT` with the suffix of your experiment directory:

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir experiments_COMMIT --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
python3 analysis/analyse_end2end.py --experiments-dir experiments_COMMIT
```

Results and shape CSVs go to `results_<commit>/`.
Trace analysis does not merge standalone convolution sweep results.

## Convolution benchmarks

Complete [Setup](#setup) first: **build and install Fconv**, then source its environment.
Build the comparison executable and run one shape:

```bash
bash benchmark/convolution/build.sh
inputs=1,1024,20,42,130
weights=2048,1024,3,3,3
output=1,2048,18,40,128
./build/convolution/convolution_benchmark "$inputs" "$weights" "$output" bf16
```

Fconv and installed ops-nn always run. Bias defaults to enabled; use `--no-bias`
or `--bias-dtype=fp32` as needed. Set up any optional backends below, then add
`--conv3d_catlass`, `--conv3d_ascendc`, and/or `--conv3d_flaggems` to the command.
The same flags work with CSV sweeps:

```bash
python3 benchmark/run_fconv_sweep.py results_COMMIT/shapes_BF16.csv --fconv-source "$FCONV_SOURCE_PATH"
```

| Technique | Input dtypes | Bias |
|---|---|---|
| Fconv | BF16, FP16, FP32 (HF32 math) | Optional |
| ops-nn | BF16, FP16, FP32 (configured for HF32 math) | Optional |
| CATLASS adapter | BF16, FP16 | Required |
| Ascend C adapter | BF16, FP16 | Optional |
| FlagGems adapter | BF16, FP16, FP32 accepted; NPU verification pending | Optional |

Each backend uses two warm-ups and one timed call. Error statistics report mean
and population variance of absolute errors against ops-nn, without a tolerance verdict.
CATLASS/Ascend C timings include device packing and unpacking; host tiling is excluded.
FlagGems compilation and host transfers are outside its NPU event timing.
Optional CSV columns appear only when requested; speedups are backend time / Fconv time.
Results: `results_<commit>/fconv_sweep/`. Logs: `experiments_<commit>/fconv_sweep/`.

### CATLASS

Requires Atlas A2/A3. Download the unmodified source, build our plugin, then
export its path in each terminal where you run the benchmark:

```bash
git clone https://gitcode.com/cann/catlass.git ../catlass
bash benchmark/convolution/conv3d_catlass/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
```

The build accepts a checkout path as its argument, otherwise uses `CATLASS_ROOT`
or sibling `../catlass`. Unsupported cases print a skip message.

The adapter selects from three compiled tile configurations using the input
shape, with no runtime tuning or per-layer search:

| Profile | Fmap L1 (M, Kd, Ci1) | Filter L1 (Kd, Ci1, N) | L0 (M, K, N) |
| --- | --- | --- | --- |
| Large | (128, 1, 4) | (1, 4, 128) | (128, 64, 128) |
| Medium | (64, 1, 1) | (1, 1, 64) | (64, 16, 64) |
| Small | (16, 1, 1) | (1, 1, 16) | (16, 16, 16) |

Large requires Cin divisible by 64, Cout >= 128, and Hout*Wout >= 128.
Medium requires Cout >= 64 and Hout*Wout >= 32. Each candidate must fit the
512 KiB L1 budget, including the input halo, weights, and bias; otherwise the
next smaller profile is tried. L0 budgets and reduction-tile alignment are
checked at compile time. Buffer stages remain (1, 1, 2, 2, 1).
This is a bounded heuristic, not an autotuned performance guarantee. Validate
device correctness and timings on the target CANN/CATLASS versions.

### Ascend C API

Uses Conv3D headers/libraries already included in CANN 9.1.0; no extra download.
Cin/Cout must be multiples of 16; unsupported cases print a skip message.

```bash
bash benchmark/convolution/conv3d_ascendc/build.sh
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"
```

### FlagGems

Requires working PyTorch/`torch_npu`. Reuses an installed Ascend Triton compiler.
Download packages on the target machine using the same Python version, then install locally:

```bash
export PIP_TRUSTED_HOST="resource.flagos.net"

python3 -m pip download \
  --only-binary=:all: \
  --dest ../flaggems-packages \
  --extra-index-url https://resource.flagos.net/repository/flagos-pypi-ascend/simple \
  flag_gems \
  decorator attrs psutil \
&& bash benchmark/convolution/conv3d_flaggems/build.sh \
&& export FCONV_PYTHON="$PWD/build/conv3d_flaggems-venv/bin/python"
```

If no Ascend Triton compiler is installed, download FlagTree too, then rerun the build:

```bash
python3 -m pip download --only-binary=:all: --dest ../flaggems-packages --extra-index-url https://resource.flagos.net/repository/flagos-pypi-ascend/simple 'flagtree==0.7.1a1+ascend3.5'
```

The script installs from local packages into a separate environment, reusing
PyTorch/NPU and Ascend Triton when available. Pass a package directory or set
`FLAGGEMS_PACKAGES` to override `../flaggems-packages`. The setup checks one BF16
shape, including its values. Other shapes compile on first use. Validation prints
each native-NPU and FlagGems stage, dumps Python stacks every 30 seconds while
waiting, and terminates after 180 seconds. Set `FCONV_FLAGGEMS_SETUP_TIMEOUT=600`
to allow a longer first compilation. Compiler reuse checks the Ascend import;
the Conv3D validation is still required to establish that the installed stack works.
The adapter calls the unmodified Python operator; no C++ plugin is needed.
[Upstream installation](https://flagos-ai.github.io/FlagGems/getting-started/install/).

- [Fconv inference bridge](fconv/README.md)
- [Model examples](examples/README.md)
