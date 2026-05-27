# Multimodal Profiling
This repository explains how to install, run and profile multimodal inference in vLLM-Omni and SGLang-Omni. An analysis of the observed behavior is also detailed.

# Installing vLLM-Omni
We recommend following the instructions explained [here](https://github.com/huawei-cpl-zurich/wiki-on-blending/blob/master/_posts/2026-02-27-set-up-vllm-ascend-latest.md). The guide includes setting up a container running Ubuntu 22 + CANN 8.5.1 + py3.11, setting up required environment variables and installing vLLM and vLLM-Ascend. vLLM-Omni can be later installed by running  

```
git clone -b v0.18.0 https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e .
```


# Installing SGLang-Omni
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
