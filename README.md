# Multimodal Profiling
This repository explains how to install, run and profile multimodal inference in vLLM-Omni and SGLang-Omni. An analysis of the observed behavior is also detailed.

# Installing vLLM-Omni
We recommend following the instructions explained [here](https://github.com/huawei-cpl-zurich/wiki-on-blending/blob/master/_posts/2026-02-27-set-up-vllm-ascend-latest.md). The guide includes setting up a container running Ubuntu 22 + CANN 8.5.1 + py3.11, setting up required environment variables and installing vLLM and vLLM-Ascend. First, we recommend creating and activating a virtual environment:
```
pip install uv
uv venv .vllm_venv
source .vllm_venv/bin/activate
```
vLLM-Omni can be installed by running
```
git clone -b v0.18.0 https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e .
```
Using v0.18.0 version of vLLM, vLLM-Ascend and vLLM-Omni is recommended.

# Running and profiling vLLM-Omni
TODO

# Installing SGLang-Omni
The installation of SGLang and SGLang-Omni can be performed using the same container setup as in vLLM (guide [here](https://github.com/huawei-cpl-zurich/wiki-on-blending/blob/master/_posts/2026-02-27-set-up-vllm-ascend-latest.md)).

First, create a virtual environment:
```
pip install uv
uv venv .sgl_venv
source .sgl_venv/bin/activate
```
Then, install SGLang with NPU support using the [documentation here](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu). SGLang-Omni can be later installed by running
```
git clone git@github.com:sgl-project/sglang-omni.git
cd sglang-omni
uv pip install -v -e .   # drop `-e` for a non-editable install
```

More details about the installation of SGLang-Omni can be found in its [official documentation](https://github.com/sgl-project/sglang-omni/blob/main/docs/get_started/installation.md).

# Running and profiling SGLang-Omni
Launch a server by doing
```
sglang serve --model-path /path/to/model --host 127.0.0.1 --port 30000
```
If the server logs "The server is fired up and ready to roll!", the server works correctly.

```
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"
export no_proxy="localhost,127.0.0.1,0.0.0.0,::1"
python3 -m sglang.bench_serving \
  --backend sglang \
  --num-prompts 64 \
  --random-range-ratio 1.0 \
  --dataset-name random \
  --random-input-len 128 \
  --random-output-len 128 \
  --max-concurrency 64 \
  --flush-cache \
  --profile \
  --profile-output-dir /root/s50057815/sglang_profile \
  --host 127.0.0.1 \
  --port 30000 \
```
  --dataset-path /root/s50057815/ShareGPT_V3_unfiltered_cleaned_split.json
