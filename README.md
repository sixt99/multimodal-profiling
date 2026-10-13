# Multimodal profiling on Ascend

This repository contains reproducible image-to-video benchmark sweeps, guarded
Fconv integration, Ascend `msprof` collection, and analysis scripts for
comparing native `Conv3DV2` execution with Fconv. It also includes smaller
vLLM-Omni, Diffusers, SGLang, and Helios examples under
[`examples/`](examples/README.md).

## Tested environment

The current benchmark work was performed with:

- Fconv source: [huawei-cpl-zurich/ops-nn-fconv-9.1.0](https://github.com/huawei-cpl-zurich/ops-nn-fconv-9.1.0)
- Container image: `quay.io/ascend/vllm-omni:v0.30.0`
- Local image ID used during testing: `96c8901953db`
- Reported image size: approximately `23.4 GB`

The image ID is a local Docker identifier, not a portable registry digest. NPU
driver devices, `/data`, and the repository must be mounted into the container
according to the host's Ascend setup.

The environment should satisfy:

```bash
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

which should print `True`.

## Repository layout

- `benchmark/run_i2v_sweep.sh`: defines and launches the experiment matrix.
- `benchmark/run_i2v.py`: executes one run, writes its manifest, and optionally
  invokes `msprof` or the Torch profiler.
- `examples/fconv/`: guarded `torch.nn.Conv3d` to Fconv integration.
- `analysis/analyse_traces.py`: per-dtype convolution throughput and paired
  shape speedup analysis.
- `analysis/analyse_trace_histograms.py`: histogram view of the trace results.
- `analysis/analyse_end2end.py`: pairs otherwise-identical Native and Fconv
  runs and compares convolution share, convolution speedup, and total profiled
  operation-time speedup.
- `results/`: generated run directories; ignored by Git.
- `plots/`: generated figures; ignored by Git.

## Install analysis and download dependencies

The inference environment supplies the Ascend PyTorch and vLLM-Omni stack.
The repository utilities additionally use:

```bash
python3 -m pip install huggingface_hub numpy pandas matplotlib requests opencv-python
```

Download the four checkpoints represented by the sweep profiles:

```bash
python3 download_models.py --dry-run
python3 download_models.py
```

By default they are stored below `/data/weights`. Use `--output-dir` or
`MODEL_DIR` to select another root.

## Configure the image-to-video sweep

Edit the marked section at the top of
[`benchmark/run_i2v_sweep.sh`](benchmark/run_i2v_sweep.sh). The available
profiles are:

- `HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled`
- `SANA-Video_2B_480p_diffusers`
- `Wan2.1-VACE-1.3B-diffusers`
- `Wan2.2-TI2V-5B-Diffusers`

The script forms the Cartesian product of each selected model's resolutions,
frame counts, inference steps, FPS values, images, prompts, and repetitions.
It prints progress as `[current/total]` and continues past failed runs.

The default vLLM-Omni runner is:

```text
/vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py
```

Override it with `RUNNER=/another/path/image_to_video.py` when the checkout is
mounted elsewhere.

## Run the benchmarks

Run the Native baseline with `msprof`:

```bash
ASCEND_RT_VISIBLE_DEVICES=6 \
ENABLE_MSPROF=true \
FCONV_ENABLE=0 \
bash benchmark/run_i2v_sweep.sh
```

Run the matching Fconv sweep:

```bash
ASCEND_RT_VISIBLE_DEVICES=6 \
ENABLE_MSPROF=true \
FCONV_ENABLE=1 \
FCONV_ALLOW_DTYPE_CAST=0 \
FCONV_SOURCE_PATH=/workspace/ops-nn-fconv-9.1.0 \
bash examples/fconv/run_with_fconv.sh \
  bash benchmark/run_i2v_sweep.sh
```

`run_with_fconv.sh` defaults Fconv to enabled, installs the Python
`sitecustomize` bridge, and prints Fconv/fallback counts at process exit. The
sweep records the Git commit from `FCONV_SOURCE_PATH` in each Fconv-enabled
`run.json`; that path identifies source provenance and does not select or alter
the installed Python package.

`FCONV_ALLOW_DTYPE_CAST=0` prevents implicit BF16/FP16-to-FP32 bridge casts.
Use `1` only when deliberately testing that compatibility path, not for a
meaningful performance comparison.

Useful sweep controls include:

```bash
REPETITIONS=3             # repeat every configuration
SKIP_EXISTING=true        # skip an equivalent completed run
VAE_USE_TILING=true
ENABLE_CPU_OFFLOAD=true
ENABLE_TORCH_PROFILER=false
```

### Preserve complete `msprof` output

By default, successful profiled runs retain the `op_summary` CSV files needed
by the analyses and delete the much larger remaining `msprof` export. Preserve
the complete profiler directory with:

```bash
ENABLE_MSPROF=true \
KEEP_MSPROF_OUTPUT=true \
bash benchmark/run_i2v_sweep.sh
```

Each run is stored under `results/<timestamp>/` and includes `run.json`, the
generated video when successful, and profiler artifacts when profiling is
enabled. The manifest records parameters, environment details, commands,
status, and Fconv metadata.

## Analyse the results

### Kernel and shape analysis

Generate per-dtype trace plots and CSV summaries:

```bash
python3 analysis/analyse_traces.py --results-dir results
```

Restrict analysis to one dtype when desired:

```bash
python3 analysis/analyse_traces.py --results-dir results --dtype BF16
```

Generate histogram versions:

```bash
python3 analysis/analyse_trace_histograms.py --results-dir results
```

These scripts compare canonical convolution shapes and compute Fconv speedup
only for shapes observed in both implementations.

### Paired Native/Fconv analysis

Match otherwise-identical completed runs and generate the comparison CSV and
plot:

```bash
python3 analysis/analyse_end2end.py --results-dir results
```

Generate frequency histograms instead of the configuration-indexed plot:

```bash
python3 analysis/analyse_end2end.py --results-dir results --histogram
```

For a quick subset, add `--max-pairs N`. Explicit `--output` and
`--plot-output` paths override the defaults.

The end-to-end analysis uses the sum of all hardware-operation durations in
the `op_summary` files, not wall-clock time and not the difference between the
first and last timestamps. “Convolution time (%)” is the eligible paired
convolution duration divided by that total operation-duration sum. Native
convolution accounting also includes the neighboring `TransData` overhead
selected by the analysis. Default outputs are:

```text
analysis/end2end_comparison.csv
plots/end2end_comparison.png
plots/trace_analysis_<DTYPE>.png
plots/trace_histograms_<DTYPE>.png
```

## Run individual examples

The complete index is [`examples/README.md`](examples/README.md). Common entry
points include:

```bash
# Wan image-to-video with vLLM-Omni
bash examples/vllm_omni/wan/run_i2v.sh

# HunyuanVideo-1.5 image-to-video with vLLM-Omni
bash examples/vllm_omni/hunyuan_1_5/run_i2v.sh

# Qwen2.5-Omni video input
bash examples/vllm_omni/qwen2_5/run_video.sh

# Synthetic video for SGLang testing
python3 examples/common/generate_test_video.py
```

All launchers expose machine-specific paths and settings through environment
variables; inspect the small launcher before running it on a new host.

## SGLang video example

Start a compatible SGLang server:

```bash
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"
export no_proxy="$NO_PROXY"
sglang serve --model-path /path/to/model --host 127.0.0.1 --port 30000
```

Then send a video request:

```bash
python3 examples/sglang/video_inference.py \
  --model-path /path/to/model \
  --video /absolute/path/to/video.mp4
```

Add `--profile-output-dir /path/to/output` to call the server's profiling
endpoints. The video path is converted to a `file://` URI, so the SGLang server
must be able to access the same absolute path. Use `--activities` to override
the default `NPU` profiler activity if required by a different server build.

For serving throughput and latency benchmarks, use `python3 -m
sglang.bench_serving` from the installed SGLang package. If video preprocessing
fails with `AclNN_Parameter_Error(EZ1001)`, try starting the server with
`--disable-fast-image-processor`.

## Profiling notes

- `msprof` can profile an arbitrary command with
  `msprof --application="python3 script.py"`.
- `op_statistic_*.csv` summarizes operation categories.
- `op_summary_*.csv` contains individual NPU operations and is the input used
  by this repository's trace analyses.
- Perfetto (`https://ui.perfetto.dev/`) and MindStudio Insight can display
  exported timelines.
- Torch profiling is useful for Python stacks and memory behavior but adds
  overhead. The sweep keeps it disabled unless explicitly requested.
