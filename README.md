# Multimodal profiling on Ascend

This repository benchmarks video-generation workloads on Ascend, with a focus
on comparing conv3d_ops_nn `Conv3DV2` kernels against
[Fconv](https://github.com/huawei-cpl-zurich/ops-nn-fconv-9.1.0). It includes
repeatable image-to-video sweeps, `msprof` collection, analysis scripts, and a
few standalone examples.

The experiments were run with:

- `quay.io/ascend/vllm-omni:v0.30.0`
- [huawei-cpl-zurich/ops-nn-fconv-9.1.0](https://github.com/huawei-cpl-zurich/ops-nn-fconv-9.1.0)

Run the repository inside the container on an Ascend host. The examples expect
the repository and `/data` to be mounted. Check that the NPU is available with:

```bash
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

It should print `True`.

## Repository layout

- `benchmark/run_i2v_sweep.sh` defines the experiment matrix.
- `benchmark/run_i2v.py` runs one experiment and writes its metadata.
- `fconv/` contains the guarded Fconv integration.
- `analysis/` contains the trace and end-to-end analysis scripts.
- `examples/` contains smaller vLLM-Omni, Diffusers, SGLang, and Helios examples.
- `experiments_<commit_label>/` contains Fconv runs for that revision.
- `experiments_conv3d_ops_nn/` contains reusable conv3d_ops_nn inference runs.
- `results_<commit_label>/` contains generated plots and CSV summaries.

Experiment and result directories are ignored by Git.

## Setup

The container already provides PyTorch, torch-npu, and vLLM-Omni. Install the
shared dependencies used by the download, example, and analysis scripts:

```bash
python3 -m pip install -r requirements.txt
```

The requirements file does not install runtime frameworks such as PyTorch,
torch-npu, vLLM-Omni, Diffusers, or SGLang. Use the versions provided by the
corresponding runtime environment.

See which models will be downloaded, then download them:

```bash
python3 download_models.py --dry-run
python3 download_models.py
```

Models are stored under `/data/weights` by default. Use `--output-dir` or
`MODEL_DIR` to change that location.

## Examples

The repository includes a few smaller examples for checking an environment or
running a single workload. Common entry points are:

```bash
# Wan image-to-video with vLLM-Omni
bash examples/vllm_omni/wan/run_i2v.sh

# HunyuanVideo 1.5 image-to-video with vLLM-Omni
bash examples/vllm_omni/hunyuan_1_5/run_i2v.sh

# Qwen2.5-Omni video input
bash examples/vllm_omni/qwen2_5/run_video.sh

# Generate a small synthetic video for testing
python3 examples/common/generate_test_video.py
```

See [`examples/README.md`](examples/README.md) for the full list. Paths can be
overridden with environment variables; check the top of each launcher before
running it on another host.

For the SGLang example, start a compatible server and send it a video request:

```bash
sglang serve --model-path /path/to/model --host 127.0.0.1 --port 30000

python3 examples/sglang/video_inference.py \
  --model-path /path/to/model \
  --video /absolute/path/to/video.mp4
```

The server must be able to read the same absolute video path. Add
`--profile-output-dir /path/to/output` if you also want to call its profiling
endpoints.

## Build and install Fconv

Fconv is a custom Ascend implementation of `Conv3d` designed primarily to
accelerate FP32 convolutions, while also supporting FP16 and BF16.

The Fconv benchmark needs both the custom CANN operator and its `fconv-npu`
Python bridge. The commands below target CANN 9.1.0 and Ascend 910B, matching
the environment used for these experiments.

First, update the Fconv checkout, build the operator package, and install it:

```bash
cd /workspace/ops-nn-fconv-9.1.0
git pull

source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash build.sh --make_clean_all
bash build.sh --pkg --soc=ascend910b --ops=fconv --vendor_name=custom -j8
./build_out/cann-ops-nn-custom_linux-aarch64.run --force
```

If Git certificate verification fails in your environment, you can run the
pull once as `GIT_SSL_NO_VERIFY=true git pull`. Avoid exporting that setting
globally because it disables TLS certificate verification.

Load the installed custom operator and build its eager-mode example:

```bash
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn/bin/set_env.bash
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH:-}"

bash build.sh --run_example fconv eager cust --vendor_name=custom
./build/test_aclnn_fconv \
  1,512,3,130,130 \
  256,512,3,3,3 \
  1,256,1,128,128 \
  fp32
```

Finally, build and install the Python bridge in the same Python, PyTorch, and
torch-npu environment used for inference:

```bash
cd /workspace/ops-nn-fconv-9.1.0/conv/fconv/pytorch
bash build_wheel.sh
python3 -m pip install --force-reinstall --no-deps dist/fconv_npu-*.whl
python3 -m unittest tests.test_fconv
```

Source both CANN environment scripts again in each new shell before using
Fconv. With `FCONV_ENABLE=1`, the sweep loads the bridge and routes supported
`Conv3d` calls to the installed operator; unsupported shapes use conv3d_ops_nn
`Conv3d`.

## Image-to-video benchmark

Edit the small configuration section at the top of
[`benchmark/run_i2v_sweep.sh`](benchmark/run_i2v_sweep.sh) to choose models,
images, prompts, resolutions, frame counts, and inference steps. The supplied
profiles cover:

- HunyuanVideo 1.5 480p I2V step-distilled
- SANA-Video 2B 480p
- Wan 2.1 VACE 1.3B
- Wan 2.2 TI2V 5B

These experiments target VAE execution in FP32. For Wan 2.2 in the vLLM-Omni
container, verify that the VAE loader in
`/vllm-workspace/vllm-omni/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py`
passes `torch_dtype=torch.float32` to
`DistributedAutoencoderKLWan.from_pretrained`. You can instead use
`torch.float16` or `torch.bfloat16` to study FP16 or BF16; Fconv supports all
three dtypes.

Run the conv3d_ops_nn baseline:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
ENABLE_MSPROF=1 \
FCONV_ENABLE=0 \
bash benchmark/run_i2v_sweep.sh
```

Run the same sweep with Fconv:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
ENABLE_MSPROF=1 \
FCONV_ENABLE=1 \
FCONV_SOURCE_PATH=/workspace/ops-nn-fconv-9.1.0 \
bash fconv/run_with_fconv.sh \
  bash benchmark/run_i2v_sweep.sh
```

`FCONV_SOURCE_PATH` is only used to record the Fconv Git commit in `run.json`;
it does not change which package is installed.

All boolean environment variables use `0` for disabled and `1` for enabled.
The sweep defaults to `FCONV_ENABLE=1` and `ENABLE_MSPROF=1`. It loads the
bridge automatically, so you can also launch it directly with
`bash benchmark/run_i2v_sweep.sh`. Set `FCONV_ENABLE=0` for a conv3d_ops_nn baseline.
`REPETITIONS` must be a positive integer.

Useful options:

```bash
REPETITIONS=3
SKIP_EXISTING=1
VAE_USE_TILING=1
ENABLE_CPU_OFFLOAD=1
ENABLE_TORCH_PROFILER=0
```

Each run gets its own timestamped directory under `experiments_conv3d_ops_nn/` when
`FCONV_ENABLE=0` (the default), or `experiments_<commit_label>/` when enabled, containing `run.json`, the
generated video, and any profiler output. The sweep prints progress as it runs
and continues if one configuration fails.

After each experiment, the sweep checks for `run.json` and `output.mp4`, plus
at least one `op_summary*.csv` when msprof is enabled. If any required file is
missing, it removes that experiment's entire directory, counts the run as
failed, and continues. Unprofiled and Torch-profiler runs do not require a CSV.
Incomplete existing runs are not reused by `SKIP_EXISTING`; the lookup leaves
their folders in place. The individual runner enables automatic removal with
`--remove-incomplete` (the sweep passes this flag automatically).

By default, successful `msprof` runs keep the operation-summary CSV files and
remove the rest of the much larger profiler export. To keep everything:

```bash
KEEP_MSPROF_OUTPUT=1 \
ENABLE_MSPROF=1 \
bash benchmark/run_i2v_sweep.sh
```

If vLLM-Omni is mounted somewhere else, override the runner path:

```bash
RUNNER=/path/to/image_to_video.py bash benchmark/run_i2v_sweep.sh
```

## Artifact directories

conv3d_ops_nn inference runs use `experiments_conv3d_ops_nn/`, independently of the Fconv
commit. Fconv-enabled runs use `experiments_<commit_label>/`. The default
`SKIP_EXISTING=1` reuses completed conv3d_ops_nn experiments with the same benchmark
parameters and profiler settings across Fconv commits. `SKIP_EXISTING=0` forces
a rerun; requests to retain the complete msprof export also rerun.

Set the Fconv label for a sweep and subsequent analysis:

```bash
export COMMIT_LABEL=c5ad48fd6b8d
FCONV_ENABLE=0 bash benchmark/run_i2v_sweep.sh  # experiments_conv3d_ops_nn/
FCONV_ENABLE=1 bash benchmark/run_i2v_sweep.sh  # experiments_c5ad48fd6b8d/
```

If unset, the label comes from `FCONV_GIT_COMMIT`, then the HEAD of
`FCONV_SOURCE_PATH` (default: the sibling `ops-nn-fconv-9.1.0` checkout).
Full 40-character SHAs are shortened to 12 characters. conv3d_ops_nn runs do not need
a label or a Fconv checkout. The sweep exports `FCONV_SOURCE_PATH`; set it to
the actual source checkout for Fconv runs, or supply `COMMIT_LABEL` explicitly.

The trace and histogram scripts take `--fconv-experiments-dir` and
`--conv3d_ops_nn-experiments-dir`. conv3d_ops_nn runs default to the sibling
`experiments_conv3d_ops_nn/` directory. Results go to `results_<label>/` for the
selected Fconv dataset, even when HEAD has changed. For example:

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir experiments_c5ad48fd6b8d --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
python3 analysis/analyse_end2end.py --experiments-dir experiments_c5ad48fd6b8d
```

The end-to-end, experiment summary, and pair-finder scripts retain
`--experiments-dir`, `--conv3d_ops_nn-experiments-dir`, and `--no-conv3d_ops_nn`. When finding the
Fconv counterpart of a shared conv3d_ops_nn run, select its revision explicitly with
`analysis/find_fconv_pair.py RUN --experiments-dir experiments_<label>`.
End-to-end comparisons still require matching experiment metadata and explicit
convolution bias settings; sharing a folder does not relax those checks. Keep
baselines representative of the same hardware, software, and benchmark settings.

The individual inference benchmark's `--experiments-dir` overrides run storage.
Explicit analysis output paths override the defaults.
CSV paths for shared runs are relative to the selected experiments directory,
so they may start with `../experiments_conv3d_ops_nn/`.

## Sweep individual convolution shapes

Run the built `test_aclnn_fconv` over a CSV containing a `shape` column:

```bash
python3 benchmark/run_fconv_sweep.py results_old/shapes_FP32.csv \
  --fconv-source /workspace/ops-nn-fconv-9.1.0
```

The executable defaults to `/workspace/ops-nn-fconv-9.1.0/build/test_aclnn_fconv`.
Use `--exe PATH` to override it.

The input can also be a folder: the sweep reads its immediate `*.csv` files
with a `shape` column. It accepts shapes such as
`1,16,1,6,6 16,16,1,1,1 1,16,1,6,6` or the parenthesized `(...) -> (...) -> (...)`
form. Shapes must describe an unpadded, stride-1 convolution. Duplicate
shape/dtype/bias combinations are run once. Dtype comes from the `dtype` column, then a
filename suffix such as `_BF16`, otherwise FP32. Use `--dtype BF16` (or FP32/FP16)
to benchmark all input shapes with a different dtype.

Each invocation writes:

- `results_<commit_label>/fconv_sweep/<timestamp>/shapes_FP32.csv` (and BF16/FP16
  files for the dtypes present), with columns
  `dtype,shape,has_bias,arithmetic_intensity,conv3d_ops_nn_tflops,fconv_tflops,speedup,conv3d_ops_nn_time_us,fconv_time_us`.
- `experiments_<commit_label>/fconv_sweep/<timestamp>/sweep.log` with all case
  outputs separated by `-----`, plus `run.json` recording commands and failures.

The commit label uses the same `COMMIT_LABEL` / `FCONV_GIT_COMMIT` overrides as
the other sweeps. Otherwise it comes from `--fconv-source`, `FCONV_SOURCE_PATH`,
or the Git checkout containing the executable. This labels the source revision;
run the executable with the corresponding built and installed Fconv package.
Run from your configured CANN environment; the sweep inherits it.
Update the Fconv checkout too: the sweep uses its bridge shape checks directly.
Unsupported shapes are skipped with a reason in `sweep.log` and `run.json`;
their CSV timings stay empty. Supported shapes run both conv3d_ops_nn and Fconv.

Use the CSV sweep here as the main benchmark entry point. The older
Fconv-repository benchmark runners and bundled text shape list have been removed.

Pass `--conv3d_catlass` to also benchmark conv3d_catlass for BF16/FP16. Build its optional
plugin using `conv/fconv/examples/conv3d_catlass/README.md` in the Fconv checkout,
set `FCONV_CONV3D_CATLASS_LIBRARY`, and rebuild the example first. conv3d_catlass uses its fixed
default tiles; measured time includes input/weight layout packing and output
unpacking on the device. Bias presence follows each CSV case. conv3d_catlass is checked
against conv3d_ops_nn with the same tolerances as Fconv, independently of Fconv's own
correctness status. FP32 prints an unavailable message and retains its original CSV
schema. BF16/FP16 files gain `conv3d_catlass_tflops`, `conv3d_catlass_time_us`, and
`conv3d_catlass_speedup`, plus `conv3d_catlass_correctness`, `conv3d_catlass_mismatches`,
`conv3d_catlass_mismatch_percent`, `conv3d_catlass_matches`, `conv3d_catlass_max_abs_error`, and
`conv3d_catlass_l2_error` only with this flag. `speedup` remains conv3d_ops_nn/Fconv time;
`conv3d_catlass_speedup` is conv3d_catlass/Fconv time. Unsupported conv3d_catlass cases keep these
fields blank with the reason in `sweep.log`.
The executable also prints each packing/kernel/unpacking stage time and the
configured Cube-core task counts. Rebuild the executable and V2 conv3d_catlass plugin
before using these checks. conv3d_catlass numerical failures retain timings and mark
the case failed.

`analysis/analyse_traces.py` analyzes only profiler `op_summary*.csv` files. It
does not read or merge the sweep's `shapes_*.csv` benchmark results.

The sweep reads each row's `has_bias` and passes `--bias` or `--no-bias` to
the executable for both conv3d_ops_nn and Fconv. Values are case-insensitive:
`True`/`1`/`yes` enable bias, and `False`/`0`/`no` disable it. Missing or blank
values default to no bias; other values raise an error. Output CSVs preserve
the selected setting. Bias uses the input dtype, matching the executable's
default. Use a rebuilt executable supporting these flags. Older sweep results
produced without bias remain no-bias measurements and require rerunning to
measure bias-enabled performance.

Both throughputs come from the executable's conv3d_ops_nn/Fconv comparison, and speedup
is `fconv_tflops / conv3d_ops_nn_tflops`. Arithmetic intensity uses FLOPs per tensor
element, matching the analysis CSVs. Results are saved after each shape.
CSVs include `correctness`, `mismatches`, `mismatch_percent`, `matches`,
`max_abs_error`, and `l2_error`. `error_code` preserves the reported operator
error (for example, `500000`); `return_code` is the process exit code (`32`
in that example). If no operator error is printed, `error_code` uses the process
exit code. Skipped and timed-out cases leave codes empty. The console prints
one command per shape; result details stay in the CSV and log.
A completed numerical comparison that fails
keeps its measured throughput and timings, marked `FAILED`. Execution errors
and timeouts leave measurements blank. Failures are logged and make the sweep
exit nonzero after processing the remaining cases.
Use `--timeout SECONDS` to change the default 600-second limit per shape,
`--output-dir PATH` to override the summary destination, and `--dry-run` to
validate inputs and print commands without running or writing files.

## Analyse the results

Compare convolution kernels and matched shapes:

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir experiments_c5ad48fd6 --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
```

You can restrict this to one dtype with `--dtype BF16` or `--dtype FP32`.
Shape CSVs are written by default to `results_<label>/shapes_<DTYPE>.csv`.
Use `--shapes-csv PATH` to choose another CSV path.

Generate histogram views of the same trace data:

```bash
python3 analysis/analyse_trace_histograms.py --fconv-experiments-dir experiments_c5ad48fd6 --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
```

Compare matching conv3d_ops_nn and Fconv runs:

```bash
python3 analysis/analyse_end2end.py --experiments-dir experiments_c5ad48fd6
```

For histograms or a smaller test set:

```bash
python3 analysis/analyse_end2end.py --experiments-dir experiments_c5ad48fd6 --histogram
python3 analysis/analyse_end2end.py --experiments-dir experiments_c5ad48fd6 --max-pairs 10
```

The end-to-end script matches runs with the same model and generation settings.
Its total time is the sum of the hardware-operation durations reported by
`msprof`, not wall-clock time. Convolution time is shown as a percentage of
that total. Both analysis scripts use the same conservative conv3d_ops_nn layout
attribution: inspect three rows before and one after each convolution, require
`TransData` in the task name, and match the physical shape, format, and dtype
of the conversion output to a convolution input (or the conversion input to
its output for a following conversion). Device and stream columns, when present,
must agree. Attribution never crosses another Conv3DV2 or Fconv on the same
stream, and each conversion can belong to at most one convolution.

When a conversion matches multiple convolutions (including an output conversion
that also matches the next convolution's input), every candidate convolution is
excluded from per-shape throughput, speedup, and per-shape timing results. Its
kernel duration remains in the run timing totals.

Ambiguous conversions, missing tensor metadata, and shapeless
`TransData_MemSet` tasks are left unassigned. Their durations remain in total
time but are excluded from convolution overhead. CSV metadata cannot prove
ownership without tensor addresses or invocation IDs, so this intentionally
under-counts uncertain overhead instead of assigning it arbitrarily. Fconv
statistics still measure its kernel alone, excluding separate bias Add and
conversion tasks; the speedup is not a complete operation latency comparison.
Existing result files must be regenerated to apply this correction.

Convolution pairing also requires matching explicit bias presence. The shapes
CSV includes `has_bias`: identical shapes with and without bias are separate
rows, and speedup stays empty unless both implementations have the same bias
setting. The end-to-end script uses the same distinction for eligible
convolution comparisons; total operation-time speedup still uses the full trace.
A valid third convolution input `[Cout]` identifies bias. Historical two-input
Fconv tasks are bias-free kernels, even if a later Add applies layer bias;
adjacent Adds are never guessed to be bias. Malformed bias shapes are excluded
from per-shape comparisons. FLOP accounting remains convolution-only.


All generated plots and CSV files default to the `results_<commit_label>/`
directory matching the selected `experiments_<commit_label>/` input. Use the scripts'
output options to choose different paths.

Shape CSVs for all dtypes include `conv3d_ops_nn_time_us` and `fconv_time_us` in
microseconds. Trace analysis reports the arithmetic mean duration per occurrence
for each shape and bias setting, including the same attributed layout overhead
as the throughput calculation. Standalone sweeps use the executable’s reported
event timings (converted from milliseconds). Missing or failed measurements
leave time cells empty. Regenerate existing CSVs to obtain the new columns.

conv3d_catlass comparison supports BF16/FP16 with bias only. With `--conv3d_catlass`, no-bias CSV cases print an unsupported message, retain conv3d_ops_nn/Fconv measurements, and leave conv3d_catlass fields blank. The sweep reads `has_bias` from each CSV row; missing bias information defaults to true. conv3d_catlass headers are used without patching.
