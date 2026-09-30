# Multimodal Profiling
This repository explains how to install, run and profile multimodal inference in vLLM-Omni and SGLang-Omni. An analysis of the observed behavior is also detailed.

## Installing vLLM-Omni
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
v0.18.0 version of vLLM, vLLM-Ascend and vLLM-Omni is recommended.

## Running and profiling vLLM-Omni (offline inference)
We provide an adapted python script to run and profile Qwen2.5-Omni-7B:
```
mkdir vllm_profile
export VLLM_TORCH_PROFILER_DIR=vllm_profile
python examples/vllm/qwen2_5_omni_end2end.py --model_path /path/to/model --query-type text
```
Set `--query-type` to `use_image`, `use_video`, or `use_audio` to profile different input modalities. Pass `--flame` to add the Python stack (flame graph) to the profiling (there will be significant overhead).

Inference of models like Qwen2.5-Omni-7B is split into 3 stages. Only Stage 0 is profiled by default. The traces are generated in a folder like `vllm_profile/stage0_rank0/ubuntu_2428089_20260528164834858_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json` and can be visualized in https://ui.perfetto.dev/ (there is a VS Code extension that supports this tool).

### Running inference with Fconv

After installing the `fconv-npu` wheel from `ops-nn-fconv/conv/fconv/pytorch`, an existing
Python or server command can be run with guarded `nn.Conv3d` replacement:

```bash
bash examples/fconv/run_with_fconv.sh python your_inference_script.py
```

Supported calls execute `aclnnFconv`; unsupported calls retain native Conv3d.
The process prints Fconv and fallback counts at exit. See
[examples/fconv/README.md](examples/fconv/README.md) for strict validation and
the temporary BF16/FP16-to-FP32 integration mode.

For more examples, check [this guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/offline_inference/qwen2_5_omni/#example-materials) or [this repository](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference).

## Installing SGLang-Omni (online inference)
SGLang and SGLang-Omni can be installed using the same container setup as for vLLM (guide [here](https://github.com/huawei-cpl-zurich/wiki-on-blending/blob/master/_posts/2026-02-27-set-up-vllm-ascend-latest.md)).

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

## Running and profiling SGLang-Omni
We provide instructions to run and profile Qwen3-Omni-30B-A3B-Instruct. First, set these global variables:
```
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"
export no_proxy="localhost,127.0.0.1,0.0.0.0,::1"
```
Launch a server by doing
```
sglang serve --model-path /path/to/model --host 127.0.0.1 --port 30000
```
If the model does not fit on a single NPU, set `--tensor-parallel-size` to the number of NPUs required. If the server logs "The server is fired up and ready to roll!", the server is running correctly.

The following command benchmarks online serving throughput and latency (check [this guide](https://github.com/sgl-project/sglang/blob/main/docs/developer_guide/bench_serving.md) for more information):
```
python3 -m sglang.bench_serving \
  --backend sglang \
  --num-prompts 64 \
  --random-range-ratio 1.0 \
  --dataset-name random \
  --random-input-len 128 \
  --random-output-len 128 \
  --max-concurrency 64 \
  --flush-cache \
  --host 127.0.0.1 \
  --port 30000 \
  --profile \
  --profile-output-dir /path/to/output
```
If the Python stack is not relevant, we recommend adding `--profiling-activities GPU`, which removes host profiling overhead. If the default dataset cannot be downloaded, download it manually with `wget --no-check-certificate`. For example:
```
wget --no-check-certificate https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
```
Then, add the flag `--dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json` to the `python3 -m sglang.bench_serving` command.

If everything went smooth, `trace_view.json` is created in a folder like `/path/to/output/1779874523.9582639/ubuntu_548569_20260527093523966_ascend_pt`. The traces can then be analysed in https://ui.perfetto.dev/ (there is a VS Code extension that supports this tool). 

`sglang.bench_serving` also supports inference on images:

```
python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name image \
  --num-prompts 64 \
  --max-concurrency 32 \
  --image-count 2 \
  --image-resolution 720p \
  --random-input-len 128 \
  --random-output-len 128 \
  --host 127.0.0.1 \
  --port 30000 \
  --profile \
  --profile-output-dir /path/to/output
```
Unfortunately, `sglang.bench_serving` does not support audio nor video formats; these formats have to be profilied manually via requests to the server. We provide an example, which can be run by doing
```
python examples/sglang/video_inference.py \
  --model_path /path/to/model \
  --path_to_video /path/to/video \
  --output_dir /path/to/output
```
If you get an error saying `AclNN_Parameter_Error(EZ1001): The self tensor cannot be larger than 8`, you can try passing `--disable-fast-image-processor` to the `sglang serve` command. A test video can be generated with `python examples/generate_video.py`.

## Compiling, running and profiling attention kernels
We recommend following [this guide](https://gitcode.com/cann/ops-transformer/blob/master/docs/QUICKSTART.md). Then, the kernel can be profiled by doing `msprof --application="bash build.sh --run_example add_example eager cust --vendor_name=custom"`.

## Additional notes
 - Any script can be profiled by running `msprof --application="python script.py"`. Traces can be analysed either with https://ui.perfetto.dev/ (no installation required) or MindStudio Insight (installation required). 
 - `msprof` generates a file named `op_statistic_{date}.csv`. This file summarizes the operations carried out in the Ascend NPU and is useful to know which kernels take most of the time.
 - `msprof` generates a file named `op_summary_{date}.csv`. This file lists the operations carried out in the Ascend NPU and is useful to know their hardware utilization.
 - An alternative to the `msprof` profiler is the PyTorch Profiler, which is particularly useful for tracing the Python call stack (e.g., generating flame graphs) and analyzing memory usage. In vLLM-Omni, many `end2end.py` examples (located in `vllm-omni/examples/offline_inference`) already support PyTorch profiling by setting the `VLLM_TORCH_PROFILER_DIR` environment variable. To enable stack traces and memory profiling, pass the following `profiler_config` when creating the Omni object:
        ```profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": os.environ["VLLM_TORCH_PROFILER_DIR"],
            "torch_profiler_with_stack": True,
            "torch_profiler_with_memory": True
           }
        ```
 - The available NPUs can be controlled with the `ASCEND_RT_VISIBLE_DEVICES` flag. If you run `python3 -c "import torch_npu; import torch; print(torch.npu.is_available())"`, the output should be `True`.
