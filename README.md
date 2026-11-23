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

Replace `COMMIT` with the suffix of your experiment directory:

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir experiments_COMMIT --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
python3 analysis/analyse_end2end.py --experiments-dir experiments_COMMIT
```

Results and shape CSVs go to `results_<commit>/`. The end-to-end analysis also
writes separate precision-specific outputs such as
`results_<commit>/report_end2end_FP32.txt` and `report_end2end_BF16.txt`.
Legacy manifests without `VAE_DTYPE` are treated as FP32.
Trace analysis automatically looks for `results_<commit>/fconv_sweep/shapes_<DTYPE>.csv`.
Pass `--sweep-fallback PATH` to use a different file or `--no-sweep-fallback`
for trace-only plots. For each dtype, shape, bias setting, and backend, it
uses the aggregate of valid trace occurrences when available. Otherwise it
takes the arithmetic mean of valid sweep timings and throughputs for that key.
The supplied sweep defines the candidate shapes when all trace occurrences
were rejected. A shape with no usable measurement from either source is omitted.

Run from existing shape summaries with:

```bash
python3 analysis/analyse_traces.py --dtype BF16 \
  --trace-shapes-csv results_1c4bd98f7376/shapes_BF16.csv
```

To process raw runs, use the experiment-directory arguments above.
The fallback plot uses `_with_sweep` in its filename and
marks sweep-backed points with crosses. Pass `--shapes-csv PATH` explicitly to
export the fallback values and each backend's measurement source. Standard
shape CSVs and convolution-share reports from raw runs use trace data.

Throughput and speedup histograms use the same automatic sweep fallback.
Run `python3 analysis/analyse_trace_histograms.py --fconv-experiments-dir experiments_COMMIT`.
When a matching sweep CSV is available, the histogram filename includes
`_with_sweep`. Use `--no-sweep-fallback` for trace-only histograms.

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

The standalone executable runs Fconv and installed ops-nn by default. Passing
one or more of `--ops-nn`, `--fconv`, `--catlass`, and `--ascendc` runs only the
selected implementations. Bias defaults to enabled; use `--no-bias` or
`--bias-dtype=fp32` as needed. The same flags work with CSV sweeps.

Select any combination of implementations with `--ops-nn`, `--fconv`,
`--catlass`, and `--ascendc`. With no implementation flags, the sweep runs all
four. Speedup and numerical-error comparisons are emitted only when `--ops-nn`
is selected.

```bash
python3 benchmark/run_fconv_sweep.py results_COMMIT/shapes_BF16.csv --fconv-source "$FCONV_SOURCE_PATH"
```

| Technique | Input dtypes | Bias |
|---|---|---|
| Fconv | BF16, FP16, FP32 (HF32 math) | Optional |
| ops-nn | BF16, FP16, FP32 (configured for HF32 math) | Optional |
| CATLASS adapter | BF16, FP16 | Required |
| Ascend C adapter | BF16, FP16 | Optional |

Each backend uses two warm-ups and one timed call. Error statistics report mean
and population variance of absolute errors against ops-nn, without a tolerance verdict.
CATLASS/Ascend C timings include device packing and unpacking; host tiling is excluded.
CSV columns appear only for selected techniques; speedups are ops-nn time divided by
the selected alternative's time and therefore appear only when ops-nn is selected.
Results use stable paths: `results_<commit>/fconv_sweep/shapes_<dtype>.csv`.
Rows already present for the same dtype, shape and bias are skipped by default,
including failed or unsupported rows. Pass `--rerun-existing` to rerun them;
measurements for unselected backends and other rows are preserved. For example:

```bash
python3 benchmark/run_fconv_sweep.py results_COMMIT/shapes_BF16.csv --rerun-existing
```

If a stable CSV is missing, the default results directory is seeded from older
timestamped sweep CSVs (latest run wins duplicate keys). Old CSVs are retained.
An explicit `--output-dir` resumes only its direct CSVs. Concurrent writers to
the same output directory are rejected; `--dry-run` writes nothing.
Logs remain timestamped under `experiments_<commit>/fconv_sweep/<timestamp>/`.

Plot a sweep with its own measurements, or use inference-trace measurements
for ops-nn/Fconv while retaining the sweep's CATLASS/AscendC measurements:

```bash
python3 analysis/analyse_sweep.py results_COMMIT/fconv_sweep/shapes_BF16.csv
python3 analysis/analyse_sweep.py results_COMMIT/fconv_sweep/shapes_BF16.csv --get-data-from-inference-traces
```

The flag loads only the matching dtype's CSV from `results_COMMIT/`: a BF16
sweep uses `shapes_BF16.csv`, and a FP32 sweep uses `shapes_FP32.csv`. It never
adds another dtype's points. Inference mode requires a single-dtype sweep.
Override the results directory with `--inference-traces-dir PATH`
if the sweep is stored elsewhere. Comparisons match dtype, shape and bias;
missing trace measurements remain missing. Inference mode uses `_inference`
output filenames, leaving the ordinary sweep plot/report intact.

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
