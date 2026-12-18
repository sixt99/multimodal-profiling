# Multimodal profiling

Profile image-to-video inference on Ascend and benchmark the Conv3D shapes found
in its traces. Run commands from this repository root.

## HPDC 2027 workflow

See the [HPDC 2027 reproduction guide](artifact/hpdc2027/README.md) for all experiment paths and commands to regenerate the figures.

| Step | Command | What it produces |
|---|---|---|
| 1. Collect inference traces | `bash artifact/hpdc2027/run_inference.sh` | Raw runs in `artifact/hpdc2027/experiments_*_inference/` |
| 2. Analyze the traces | `bash artifact/hpdc2027/analyse_inference.sh` | Inference reports and the input files `artifact/hpdc2027/results_<commit>_inference/shapes_FP32.csv` and `shapes_BF16.csv` |
| 3. Benchmark the extracted shapes | `bash artifact/hpdc2027/run_standalone.sh --profile-ops-nn` | Standalone measurement CSVs in `artifact/hpdc2027/results_<commit>_standalone/` |
| 4. Analyze standalone measurements | `python3 artifact/hpdc2027/analyse_standalone.py` | FP32 and BF16 figures and reports beside the measurement CSVs |

Start with step 2 if you already have the inference traces. Start with step 3
if you already have both input CSVs. Complete [Setup](#setup) and
[build the benchmark](#convolution-benchmarks) before running step 3. Include
`--profile-ops-nn` when you want the ops-nn preprocessing breakdown and have
`msprof` on `PATH`.

The two directories can contain CSVs with the same names. The files directly
under `artifact/hpdc2027/results_<commit>_inference/` come from inference and supply the sweep inputs. The
files under `artifact/hpdc2027/results_<commit>_standalone/` contain standalone measurements for comparing
backends. When resuming a sweep, reuse the same command. Use `--rerun-existing`
when you want to measure cases again.

### Compare a rerun with the reference

Under `artifact/hpdc2027/`, only reference results use the `GT_` prefix.
Raw `experiments_*` folders are local and excluded from Git. The analysis
launcher reads them directly and writes to unprefixed `results_*` folders.

Compare the new `results_<commit>_inference/` CSVs with
`GT_results_1c4bd98f7376_inference/`. Match rows by `dtype`, `shape` and
`has_bias`. The reference has 2,016 FP32 and 1,711 BF16 rows. Timings can
vary between runs.

To benchmark the reference shapes directly after setup and compilation, run

```bash
SWEEP_INPUT_DIR=artifact/hpdc2027/GT_results_1c4bd98f7376_inference \
  bash artifact/hpdc2027/run_standalone.sh
```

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

## Image-to-video inference

Set `MODEL_DIR` if the weights are outside `/data/weights`. Review inference settings in `artifact/hpdc2027/run_inference.sh`, then run:

```bash
FCONV_ENABLE=0 bash artifact/hpdc2027/run_inference.sh
FCONV_ENABLE=1 bash artifact/hpdc2027/run_inference.sh
```

Traces go to `artifact/hpdc2027/experiments_conv3d_ops_nn_inference/` and `artifact/hpdc2027/experiments_<commit>_inference/`.
Set `ASCEND_RT_VISIBLE_DEVICES` to choose the NPU (default: 0).

### VAE precision in vLLM-Omni

Inside the inference container, patch the four known Wan/Hunyuan FP32 VAE
loading arguments once (the default source checkout is `/vllm-workspace/vllm-omni`):

```bash
python3 benchmark/patch_vae_dtype.py --check
python3 benchmark/patch_vae_dtype.py
VAE_DTYPE=bf16 FCONV_ENABLE=0 bash artifact/hpdc2027/run_inference.sh
```

Use `VAE_DTYPE=fp32`, or leave it unset, to pass the original `torch.float32`
loading argument. The script backs up each changed file as `*.py.vae-dtype.bak`,
preserves unrelated edits, and refuses unexpected VAE dtype configurations.
It can be rerun safely. Restart inference processes after patching. Review the
changes with `git -C /vllm-workspace/vllm-omni diff` and retain them as a commit
in that checkout if you maintain it. Recheck the patch after updating the container.

This switch covers those four pipeline loaders, not every model/backend. Verify
BF16 input compatibility and video quality with a short run before running all inference configurations.
FP32 preserves the original loading choice; bitwise reproducibility still depends
on the runtime. Run metadata records the effective VAE dtype; automatic skip
matching and end-to-end analysis keep FP32 and BF16 experiments separate.

## Analyse traces

To run the trace, end-to-end, and video-quality analyses together, run
`bash artifact/hpdc2027/analyse_inference.sh`. It waits for the jobs to finish and writes their logs
to `artifact/hpdc2027/results_<commit>_inference/analysis-logs/`.

From the repository root, run the analyses with their default input directories.

```bash
python3 analysis/analyse_traces.py
python3 analysis/analyse_end2end.py
```

By default, both scripts read `artifact/hpdc2027/experiments_<commit>_inference/` and include
`artifact/hpdc2027/experiments_conv3d_ops_nn_inference/` if it exists. They resolve the commit label from
`COMMIT_LABEL`, then `FCONV_GIT_COMMIT`, then the current Fconv checkout.

To select a different dataset, replace `COMMIT` with its commit label.

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir artifact/hpdc2027/experiments_COMMIT_inference --conv3d_ops_nn-experiments-dir artifact/hpdc2027/experiments_conv3d_ops_nn_inference
python3 analysis/analyse_end2end.py --experiments-dir artifact/hpdc2027/experiments_COMMIT_inference
```

Results and shape CSVs go to `artifact/hpdc2027/results_<commit>_inference/`. The end-to-end analysis also
writes separate precision-specific outputs such as
`artifact/hpdc2027/results_<commit>_inference/report_end2end_VAE_FP32.txt` and `report_end2end_VAE_BF16.txt`.
Legacy manifests without `VAE_DTYPE` are treated as FP32.
Run from existing shape summaries with:

```bash
python3 analysis/analyse_traces.py --dtype BF16 \
  --trace-shapes-csv artifact/hpdc2027/GT_results_1c4bd98f7376_inference/shapes_BF16.csv \
  --output artifact/hpdc2027/results_1c4bd98f7376_inference/trace_analysis.png
```

Use either of the command forms above to process raw runs.
The scatter plot is saved as `trace_analysis_<DTYPE>.png`. Use
`--shapes-csv PATH` to choose where to write shape aggregates from raw traces.
Shapes that cannot be safely identified are omitted.

Pass `--histograms` to create `trace_histograms_<DTYPE>.png` from the same
trace pass, as the campaign analysis script does.

To get ops-nn layout timings from saved profiler traces, run the analysis below.

```bash
python3 analysis/analyse_ops_nn_preprocessing.py artifact/hpdc2027/experiments_conv3d_ops_nn_inference \
  --output artifact/hpdc2027/results_COMMIT_inference/ops_nn_trace_preprocessing.csv
```

The CSV averages attributed device task durations by dtype, shape, and bias.
It reports input packing, weight packing, convolution, output unpacking, and
other tasks attributed to the call. The `samples` column gives the number of
observed calls per row. Ambiguous conversions and incomplete blocked calls
are excluded. Use `--jobs N` to process trace files in parallel.

## Convolution benchmarks

Complete [Setup](#setup) to install Fconv and source its environment. Then build
the benchmark and run one shape.

```bash
bash benchmark/convolution/build.sh
./build/convolution/convolution_benchmark 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16
```

The standalone benchmark runs Fconv and ops-nn by default. Bias is enabled by
default. Use `--no-bias` or `--bias-dtype=fp32` to change it.

### Run a standalone Conv3D sweep

The standalone launcher benchmarks both precisions. Run step 4 separately to generate plots and reports.
Set `SWEEP_INPUT_DIR` to read shape CSVs from
another directory. Use `--dry-run` to preview the commands.

For a sweep of one CSV, call the Python runner directly. Replace `COMMIT` with
the Fconv commit label.

```bash
python3 benchmark/run_conv3d_sweep.py artifact/hpdc2027/results_COMMIT_inference/shapes_BF16.csv
```

The benchmark executable and Python sweep runner accept `--ops-nn`, `--fconv`,
`--catlass`, and `--ascendc` to select backends. The sweep tries all four by
default and reads bias settings from the input CSV. Selecting ops-nn enables
speedup and error comparisons against it.

The sweep requires five-dimensional input, weight, and output shapes that
describe an unpadded, stride-1 convolution. An incompatible CSV row stops
input validation before benchmarking starts.

| Backend | Dtypes | Bias |
|---|---|---|
| Fconv | BF16, FP16, FP32 (HF32 math) | Optional |
| ops-nn | BF16, FP16, FP32 (configured for HF32 math) | Optional |
| CATLASS | BF16, FP16 | Required |
| Ascend C | BF16, FP16 | Optional |

CATLASS and Ascend C use two warm-ups followed by three device-event timed
calls. The sweep records the arithmetic mean of the total and four stages
in microseconds: input packing, weight packing, convolution, and output
unpacking. Stage columns end in `_input_pack_time_us`, `_weight_pack_time_us`,
`_convolution_time_us`, and `_output_unpack_time_us`, with the backend name
as a prefix. Host tiling happens before timing starts.

Full ops-nn and Fconv also use two warm-ups followed by three timed calls.

For each eligible Fconv case, the sweep runs three preprocessing modes by
default. Each mode uses two warm-ups and records the mean of three timed calls
in microseconds.

| Mode | CSV column |
|---|---|
| `input` | `fconv_preprocess_input_time_us` |
| `weights` | `fconv_preprocess_weights_time_us` |
| `both` | `fconv_preprocess_time_us` |

The sweep writes `artifact/hpdc2027/results_<commit>_standalone/shapes_<dtype>.csv`. Each
`updated_at_utc` timestamp shows when that row was last updated. Existing
results are reused by dtype, shape, and bias. The sweep fills in missing
preprocessing timings for eligible rows with a full Fconv timing.

Use `--rerun-existing` to repeat selected measurements, `--dry-run` to preview
commands, or `--output-dir` to select another results directory. Logs go to
`artifact/hpdc2027/experiments_<commit>_standalone/<timestamp>/`.

### Measure ops-nn preprocessing in the sweep

With `msprof` on `PATH`, add `--profile-ops-nn` to the sweep command. To run
just the ops-nn measurements, use:

```bash
python3 benchmark/run_conv3d_sweep.py artifact/hpdc2027/results_COMMIT_inference/shapes_BF16.csv --ops-nn --profile-ops-nn
```

For each pending case, the sweep profiles five sequential calls on the
benchmark's shared stream. It verifies that the complete operator sequence
repeats five times, then averages the last three calls after two warm-ups.
The six `conv3d_ops_nn_profiler_*` columns report the device span, input packing,
weight packing, convolution, output unpacking, and other device work in
microseconds. Every task in a timed call contributes to a stage or to other
device work. The detailed CSV also records warm-up tasks.

An incomplete or non-repeating capture leaves the profiler fields blank and
logs an error. Existing sweep rows receive missing profiler columns on the next
profiled run. Speedups use the full device-event timing.

### Plot standalone Conv3D results

Generate both figures and reports from the saved measurements without running the benchmark again.

```bash
python3 artifact/hpdc2027/analyse_standalone.py
```

For a single CSV, run the underlying plotter directly.

```bash
python3 analysis/analyse_conv3d_sweep.py artifact/hpdc2027/results_COMMIT_standalone/shapes_BF16.csv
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
