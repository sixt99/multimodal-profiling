# Examples

Run from the repository root with the selected runtime and model weights installed.
Each launcher exposes paths and settings through environment variables.

| Runtime | Examples |
| --- | --- |
| Diffusers | [HunyuanVideo](diffusers/hunyuan_1_5_i2v.py) |
| Helios | [Setup and launch](helios/README.md) |
| SGLang | [Video client](sglang/video_inference.py) |
| vLLM-Omni | [Hunyuan](vllm_omni/hunyuan_1_5/), [Qwen2.5](vllm_omni/qwen2_5/), [Qwen3](vllm_omni/qwen3/), [Wan](vllm_omni/wan/) |
| vLLM-Omni 0.20 | [Wan server/client](vllm_omni/wan_20/README.md) |

```bash
python3 examples/common/generate_test_video.py
python3 examples/diffusers/hunyuan_1_5_i2v.py --help
```
