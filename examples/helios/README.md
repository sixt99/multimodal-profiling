# Helios On Ascend A3

This folder captures the exact setup that worked for running
[PKU-YuanGroup/Helios](https://github.com/PKU-YuanGroup/Helios) on Ascend A3 in
two modes:

1. Native Helios `infer_helios.py` on `torch_npu`
2. `vLLM-Omni v0.18.0` using the upstream Helios offline example

The model weights were placed on the A3 host at:

```bash
/data/weights/Helios-Distilled
```

Current prepared code locations on a3:

- native Helios repo inside container `helios-exp`:
  - `/workspace/Helios`
- host-copied native Helios repo used for the fresh re-verification:
  - `/home/s84417238/Helios-native-prepared`
- working `vLLM-Omni` repo inside container `helios-omni18-ipc-exp`:
  - `/workspace/vllm-omni`

Current host-side weight location on a3:

- `/data/weights/Helios-Distilled`

## What Was Required

### Native `torch_npu`

Upstream Helios is CUDA-oriented. We had to patch three files:

- `infer_helios.py`
- `helios/modules/helios_kernels/__init__.py`
- `helios/diffusers_version/scheduling_helios_diffusers.py`

The patch is provided as
[helios_native_npu.patch](./helios_native_npu.patch).

The patch does three important things:

- adds an NPU device path and HCCL initialization instead of assuming CUDA/NCCL
- disables CUDA-only fast paths on NPU
- fixes scheduler tensors to stay in `float32`, which avoided dtype issues on Ascend

Two operational details also mattered:

- source CANN and ATB env scripts before running Helios
- mount `/data` into the native container; otherwise `/data/weights/Helios-Distilled`
  is invisible and Diffusers falls back to a network lookup

Dependencies we actually needed on top of the base Ascend image:

- NPU/Torch stack came from the base Ascend image / prepared container
- extra user-space packages required for `infer_helios.py`:
  - `diffusers` (`0.39.0.dev0` worked for us)
  - `accelerate==1.12.0`
  - `omegaconf==2.3.0`
  - `imageio==2.37.3`
  - `imageio-ffmpeg==0.6.0`
  - `ftfy==6.3.1`
  - `antlr4-python3-runtime`
  - `wcwidth`

Important native flag detail:

- set both `--base_model_path` and `--transformer_path` to the local weight path
- setting only `--base_model_path` still leaves `--transformer_path` on the
  default Hugging Face repo id, which causes an unwanted network lookup

### `vLLM-Omni`

The working line was `v0.18.0`.

The critical runtime fix was:

- start the container with `--ipc=host`

Without `--ipc=host`, Helios on `vLLM-Omni` loaded and warmed up, then hung on
shared-memory broadcast waits.

The other flags that mattered were:

- `--vae-use-slicing`
- `--vae-use-tiling`
- `--enable-layerwise-offload`
- `--enforce-eager`

Dependencies we actually needed on top of the base Ascend image:

- `git clone -b v0.18.0 https://github.com/vllm-project/vllm-omni.git`
- `VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e .`
- extra pip installs that were required during bring-up:
  - `aenum`
  - `omegaconf`
  - `diffusers`
  - `accelerate`
  - `imageio[ffmpeg]`
  - `prettytable`
  - `janus`
  - `cache-dit`

## Native Helios Setup

Use a container that can see `/data/weights`. This is the minimum working shape:

```bash
docker run -d \
  --name helios-native-mounted-exp \
  --privileged \
  --net=host \
  --ipc=host \
  -v /data:/data \
  -v /home:/home \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/hccn.conf:/etc/hccn.conf \
  quay.io/ascend/vllm-ascend:v0.19.1rc1-a3-openeuler \
  sleep infinity
```

Inside the container:

```bash
cd /home/$USER
git clone https://github.com/PKU-YuanGroup/Helios.git Helios-native-prepared
cd Helios-native-prepared
git apply /path/to/helios_native_npu.patch

# The fresh native container also needed these user-space packages.
python3 -m pip install \
  accelerate==1.12.0 \
  omegaconf==2.3.0 \
  imageio==2.37.3 \
  imageio-ffmpeg==0.6.0 \
  ftfy==6.3.1

# diffusers must include ContextParallelConfig; our working container had
# diffusers 0.39.0.dev0.
```

Then run the host-side launcher from this folder:

```bash
CONTAINER_NAME=helios-native-data-exp \
HELIOS_REPO=/home/s84417238/Helios-native-prepared \
MODEL_PATH=/data/weights/Helios-Distilled \
TRANSFORMER_PATH=/data/weights/Helios-Distilled \
bash examples/helios/run_helios_native_npu.sh
```

## `vLLM-Omni` Setup

The working container image line was:

```bash
quay.io/ascend/vllm-ascend:v0.18.0rc1-a3
```

Start it with `--ipc=host` and mount the host weights:

```bash
docker run -d \
  --name helios-omni18-ipc-exp \
  --privileged \
  --net=host \
  --ipc=host \
  -v /data:/data \
  -v /home:/home \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/hccn.conf:/etc/hccn.conf \
  quay.io/ascend/vllm-ascend:v0.18.0rc1-a3 \
  sleep infinity
```

Inside the container:

```bash
cd /workspace
git clone -b v0.18.0 https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e .
pip install aenum omegaconf diffusers accelerate "imageio[ffmpeg]" prettytable janus cache-dit
```

Then run:

```bash
CONTAINER_NAME=helios-omni18-ipc-exp \
VLLM_OMNI_REPO=/workspace/vllm-omni \
MODEL_PATH=/data/weights/Helios-Distilled \
bash examples/helios/run_helios_vllm_omni_npu.sh
```

## Sanity Commands

Native Helios uses the current CLI names:

- `--base_model_path`
- `--output_folder`

not the older `--model_path` / `--output_dir` pair.

For a quick native smoke test:

```bash
PROMPT="A fish is swimming in a small bowl." \
NUM_FRAMES=33 \
bash examples/helios/run_helios_native_npu.sh
```

For a ~10 second `vLLM-Omni` run:

```bash
PROMPT="A cat dressed as a medieval Japan samurai, caressing its own head with a smart expression." \
NUM_FRAMES=165 \
FPS=16 \
OUTPUT_PATH=/workspace/output_helios_omni_10s_cat/helios_omni_10s_cat.mp4 \
bash examples/helios/run_helios_vllm_omni_npu.sh
```

## What Already Exists On A3

If you want to reuse the current experiment state instead of rebuilding:

- host weights:
  - `/data/weights/Helios-Distilled`
- native patched Helios checkout:
  - container `helios-exp`
  - repo path `/workspace/Helios`
- native fresh re-verification container:
  - container `helios-native-data-exp`
  - repo path `/home/s84417238/Helios-native-prepared`
  - verified output:
    - `/workspace/output_helios/native_reverify_data_weights/0000_t2v_1780491371.mp4`
- working `vLLM-Omni` checkout:
  - container `helios-omni18-ipc-exp`
  - repo path `/workspace/vllm-omni`
