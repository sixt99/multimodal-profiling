# Multimodal profiling on Ascend

This repository benchmarks video-generation workloads on Ascend, with a focus
on comparing native `Conv3DV2` kernels against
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
- `experiments_<commit_label>/` contains raw benchmark runs.
- `results_<commit_label>/` contains generated plots and CSV summaries.

Both output directories are ignored by Git.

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
Fconv. The benchmark launcher then loads the bridge and routes supported
`Conv3d` calls to the installed operator; unsupported shapes use native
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

Run the native baseline:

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

Useful options:

```bash
REPETITIONS=3
SKIP_EXISTING=1
VAE_USE_TILING=1
ENABLE_CPU_OFFLOAD=1
ENABLE_TORCH_PROFILER=0
```

Each run gets its own directory under `experiments_<commit_label>/`, containing `run.json`, the
generated video, and any profiler output. The sweep prints progress as it runs
and continues if one configuration fails.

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

Set `COMMIT_LABEL` to use one directory pair for a native/Fconv comparison:

```bash
export COMMIT_LABEL=c5ad48fd6
# Both native and Fconv sweeps now write to experiments_c5ad48fd6/.
```

If unset, the label comes from `FCONV_GIT_COMMIT`, then the HEAD of
`FCONV_SOURCE_PATH` (when set), otherwise this profiling repository's HEAD.
Full 40-character SHAs are shortened to 12 characters. Use the same label for
both sweeps and subsequent analysis. In particular, select the Fconv commit
also for the native baseline. The sweep exports `FCONV_SOURCE_PATH` for both
modes; set it to the actual source checkout, or supply `COMMIT_LABEL` explicitly.

No symlinks or unversioned directories are required. Analysis follows the label
of an explicit `--experiments-dir experiments_<label>` even if HEAD has changed.
All analysis scripts accept `--experiments-dir`; the individual benchmark also
accepts it. Existing explicit output paths still override the defaults.
For legacy data, `--experiments-dir experiments` keeps writing to `results/`.
Existing artifacts are not renamed or assigned a commit retroactively.

## Analyse the results

Compare convolution kernels and matched shapes:

```bash
python3 analysis/analyse_traces.py --experiments-dir experiments_c5ad48fd6
```

You can restrict this to one dtype with `--dtype BF16` or `--dtype FP32`.

Generate histogram views of the same trace data:

```bash
python3 analysis/analyse_trace_histograms.py --experiments-dir experiments_c5ad48fd6
```

Compare matching native and Fconv runs:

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
that total. Native convolution accounting also includes the nearby `TransData`
operations selected by the analysis.

All generated plots and CSV files default to the `results_<commit_label>/`
directory matching the selected `experiments_<commit_label>/` input. Use the scripts'
output options to choose different paths.
