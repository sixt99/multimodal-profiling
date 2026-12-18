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

### VAE precision in vLLM-Omni

Inside the inference container, patch the four known Wan/Hunyuan FP32 VAE
loading arguments once (the default source checkout is `/vllm-workspace/vllm-omni`):

```bash
python3 benchmark/patch_vae_dtype.py --check
python3 benchmark/patch_vae_dtype.py
VAE_DTYPE=bf16 FCONV_ENABLE=0 bash benchmark/run_i2v_sweep.sh
```

Use `VAE_DTYPE=fp32`, or leave it unset, to pass the original `torch.float32`
loading argument. The script backs up each changed file as `*.py.vae-dtype.bak`,
preserves unrelated edits, and refuses unexpected VAE dtype configurations.
It can be rerun safely. Restart inference processes after patching. Review the
changes with `git -C /vllm-workspace/vllm-omni diff` and retain them as a commit
in that checkout if you maintain it. Recheck the patch after updating the container.

This switch covers those four pipeline loaders, not every model/backend. Verify
BF16 input compatibility and video quality with a short run before a sweep.
FP32 preserves the original loading choice; bitwise reproducibility still depends
on the runtime. Run metadata records the effective VAE dtype; automatic skip
matching and end-to-end analysis keep FP32 and BF16 experiments separate.

## Analyse traces

From the repository root, run the analyses with their default input directories.

```bash
python3 analysis/analyse_traces.py
python3 analysis/analyse_end2end.py
```

By default, both scripts read `experiments_<commit>/` and include
`experiments_conv3d_ops_nn/` if it exists. They resolve the commit suffix from
`COMMIT_LABEL`, then `FCONV_GIT_COMMIT`, then the current Fconv checkout.

To select a different dataset, replace `COMMIT` with its directory suffix.

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir experiments_COMMIT --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
python3 analysis/analyse_end2end.py --experiments-dir experiments_COMMIT
```

Results and shape CSVs go to `results_<commit>/`. The end-to-end analysis also
writes separate precision-specific outputs such as
`results_<commit>/report_end2end_VAE_FP32.txt` and `report_end2end_VAE_BF16.txt`.
Legacy manifests without `VAE_DTYPE` are treated as FP32.
Run from existing shape summaries with:

```bash
python3 analysis/analyse_traces.py --dtype BF16 \
  --trace-shapes-csv results_1c4bd98f7376/shapes_BF16.csv
```

Use either of the command forms above to process raw runs.
The scatter plot is saved as `trace_analysis_<DTYPE>.png`. Use
`--shapes-csv PATH` to choose where to write shape aggregates from raw traces.
Shapes that cannot be safely identified are omitted.

Pass `--histograms` to create `trace_histograms_<DTYPE>.png` from the same
trace pass, as `run_analyses.sh` does.

## Convolution benchmarks

Complete [Setup](#setup) to install Fconv and source its environment. Then build
the benchmark and run one shape.

```bash
bash benchmark/convolution/build.sh
./build/convolution/convolution_benchmark 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16
```

The standalone benchmark runs Fconv and ops-nn by default. Bias is enabled by
default. Use `--no-bias` or `--bias-dtype=fp32` to change it.

### Run a sweep

Replace `COMMIT` in the sweep and plot examples with the suffix of your
`results_<commit>/` directory.

```bash
python3 benchmark/run_fconv_sweep.py results_COMMIT/shapes_BF16.csv
```

Both commands accept `--ops-nn`, `--fconv`, `--catlass`, and `--ascendc` to
select backends. The sweep tries all four by default and reads bias settings
from the input CSV. Selecting ops-nn enables speedup and error comparisons
against it.

The sweep requires five-dimensional input, weight, and output shapes that
describe an unpadded, stride-1 convolution. An incompatible CSV row stops
input validation before benchmarking starts.

| Backend | Dtypes | Bias |
|---|---|---|
| Fconv | BF16, FP16, FP32 (HF32 math) | Optional |
| ops-nn | BF16, FP16, FP32 (configured for HF32 math) | Optional |
| CATLASS | BF16, FP16 | Required |
| Ascend C | BF16, FP16 | Optional |

Full convolution measurements use two warm-ups and one timed call. CATLASS
and Ascend C timings include device packing and unpacking and exclude host tiling.

For each eligible Fconv case, the sweep runs three preprocessing modes by
default. Each mode uses two warm-ups and records the mean of three timed calls
in microseconds.

| Mode | CSV column |
|---|---|
| `input` | `fconv_preprocess_input_time_us` |
| `weights` | `fconv_preprocess_weights_time_us` |
| `both` | `fconv_preprocess_time_us` |

The sweep writes `results_<commit>/fconv_sweep/shapes_<dtype>.csv`. Each
`updated_at_utc` timestamp shows when that row was last updated. Existing
results are reused by dtype, shape, and bias. The sweep fills in missing
preprocessing timings for eligible rows with a full Fconv timing.

Use `--rerun-existing` to repeat selected measurements, `--dry-run` to preview
commands, or `--output-dir` to select another results directory. Logs go to
`experiments_<commit>/fconv_sweep/<timestamp>/`.
To replace older single-call preprocessing timings with three-call averages,
rebuild the benchmark and run the sweep with `--rerun-existing`.

### Plot sweep results

```bash
python3 analysis/analyse_sweep.py results_COMMIT/fconv_sweep/shapes_BF16.csv
```

Add `--get-data-from-inference-traces` to use trace measurements for ops-nn
and Fconv in a single-dtype sweep. It matches by dtype, shape, and bias and
adds an `_inference` suffix to plot and report filenames. Use
`--inference-traces-dir PATH` to select another trace CSV directory.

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

- [Fconv inference bridge](fconv/README.md)
- [Model examples](examples/README.md)
