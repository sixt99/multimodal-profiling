# Multimodal profiling on Ascend

This repository benchmarks video-generation workloads on Ascend, with a focus
on comparing native `Conv3DV2` kernels against
[Fconv](https://github.com/huawei-cpl-zurich/ops-nn-fconv-9.1.0). It includes
repeatable image-to-video sweeps, `msprof` collection, analysis scripts, and a
few standalone examples.

The experiments were run with:

- `quay.io/ascend/vllm-omni:v0.30.0`
- [huawei-cpl-zurich/ops-nn-fconv-9.1.0](https://github.com/huawei-cpl-zurich/ops-nn-fconv-9.1.0)

You will need an Ascend host with the NPU devices, `/data`, and this repository
mounted into the container. A quick environment check is:

```bash
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

It should print `True`.

## What is where

- `benchmark/run_i2v_sweep.sh` defines the experiment matrix.
- `benchmark/run_i2v.py` runs one experiment and writes its metadata.
- `examples/fconv/` contains the guarded Fconv integration.
- `analysis/` contains the trace and end-to-end analysis scripts.
- `examples/` contains smaller vLLM-Omni, Diffusers, SGLang, and Helios examples.
- `results/` and `plots/` contain generated output and are ignored by Git.

## Setup

The container already provides PyTorch, torch-npu, and vLLM-Omni. Install the
extra packages used by the helper and analysis scripts:

```bash
python3 -m pip install huggingface_hub numpy pandas matplotlib requests opencv-python
```

See which models will be downloaded, then download them:

```bash
python3 download_models.py --dry-run
python3 download_models.py
```

Models are stored under `/data/weights` by default. Use `--output-dir` or
`MODEL_DIR` to change that location.

## Run the image-to-video benchmark

Edit the small configuration section at the top of
[`benchmark/run_i2v_sweep.sh`](benchmark/run_i2v_sweep.sh) to choose models,
images, prompts, resolutions, frame counts, and inference steps. The supplied
profiles cover:

- HunyuanVideo 1.5 480p I2V step-distilled
- SANA-Video 2B 480p
- Wan 2.1 VACE 1.3B
- Wan 2.2 TI2V 5B

Run the native baseline:

```bash
ASCEND_RT_VISIBLE_DEVICES=6 \
ENABLE_MSPROF=true \
FCONV_ENABLE=0 \
bash benchmark/run_i2v_sweep.sh
```

Run the same sweep with Fconv:

```bash
ASCEND_RT_VISIBLE_DEVICES=6 \
ENABLE_MSPROF=true \
FCONV_ENABLE=1 \
FCONV_ALLOW_DTYPE_CAST=0 \
FCONV_SOURCE_PATH=/workspace/ops-nn-fconv-9.1.0 \
bash examples/fconv/run_with_fconv.sh \
  bash benchmark/run_i2v_sweep.sh
```

`FCONV_ALLOW_DTYPE_CAST=0` prevents the bridge from silently casting BF16 or
FP16 convolutions to FP32. This is the right setting for a direct performance
comparison. `FCONV_SOURCE_PATH` is only used to record the Fconv Git commit in
`run.json`; it does not change which package is installed.

Useful options:

```bash
REPETITIONS=3
SKIP_EXISTING=true
VAE_USE_TILING=true
ENABLE_CPU_OFFLOAD=true
ENABLE_TORCH_PROFILER=false
```

Each run gets its own directory under `results/`, containing `run.json`, the
generated video, and any profiler output. The sweep prints progress as it runs
and continues if one configuration fails.

By default, successful `msprof` runs keep the operation-summary CSV files and
remove the rest of the much larger profiler export. To keep everything:

```bash
KEEP_MSPROF_OUTPUT=true \
ENABLE_MSPROF=true \
bash benchmark/run_i2v_sweep.sh
```

If vLLM-Omni is mounted somewhere else, override the runner path:

```bash
RUNNER=/path/to/image_to_video.py bash benchmark/run_i2v_sweep.sh
```

## Analyse the results

Compare convolution kernels and matched shapes:

```bash
python3 analysis/analyse_traces.py --results-dir results
```

You can restrict this to one dtype with `--dtype BF16` or `--dtype FP32`.

Generate histogram views of the same trace data:

```bash
python3 analysis/analyse_trace_histograms.py --results-dir results
```

Compare matching native and Fconv runs:

```bash
python3 analysis/analyse_end2end.py --results-dir results
```

For histograms or a smaller test set:

```bash
python3 analysis/analyse_end2end.py --results-dir results --histogram
python3 analysis/analyse_end2end.py --results-dir results --max-pairs 10
```

The end-to-end script matches runs with the same model and generation settings.
Its total time is the sum of the hardware-operation durations reported by
`msprof`, not wall-clock time. Convolution time is shown as a percentage of
that total. Native convolution accounting also includes the nearby `TransData`
operations selected by the analysis.

Plots are written to `plots/`; the end-to-end comparison table is written to
`analysis/end2end_comparison.csv`. Use `--output` and `--plot-output` to
choose different paths.

## Other examples

See [`examples/README.md`](examples/README.md) for the complete list. Common
entry points are:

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

The launchers keep machine-specific paths in environment variables, so check
the top of a script before using it on another host.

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
