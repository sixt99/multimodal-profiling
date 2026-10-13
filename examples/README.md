# Examples

Examples are organized first by runtime or integration, then by model family.
Run commands from the repository root unless an example says otherwise.

Each runtime still needs its own Python environment and model weights. The
small common utility uses OpenCV (`opencv-python`), the SGLang client uses
`requests`, and the native Hunyuan example requires an NPU-enabled PyTorch and
Diffusers installation. The vLLM-Omni examples require a compatible
vLLM/vLLM-Ascend/vLLM-Omni environment.

## Common utilities

- `common/generate_test_video.py`: generate the synthetic video used by the
  SGLang example. Run `python3 examples/common/generate_test_video.py`.

## Diffusers

- `diffusers/hunyuan_1_5_i2v.py`: native Diffusers HunyuanVideo-1.5
  image-to-video inference. Run it from the repository root and use `--help`
  to override the model, image, device, or output.

## Fconv

- `fconv/run_with_fconv.sh`: run another command with the Fconv Conv3d bridge.
- `fconv/README.md`: installation, validation, and environment details.

## Helios

- `helios/README.md`: Ascend setup and verified native/vLLM-Omni workflows.
- `helios/run_helios_native_npu.sh`: native Helios launcher.
- `helios/run_helios_vllm_omni_npu.sh`: vLLM-Omni Helios launcher.

## SGLang

- `sglang/video_inference.py`: OpenAI-compatible video request example. It
  validates the input video and enables profiling only when
  `--profile-output-dir` is supplied.

## vLLM-Omni

- `vllm_omni/hunyuan_1_5/`: HunyuanVideo-1.5 image-to-video launcher.
- `vllm_omni/qwen2_5/`: Qwen2.5-Omni inference and video launcher.
- `vllm_omni/qwen3/`: Qwen3-Omni inference and launcher.
- `vllm_omni/wan/`: Wan image-to-video and text-to-video examples.
- `vllm_omni/wan_20/`: Wan vLLM-Omni 0.20 server/client workflow.

The shell launchers accept machine-specific paths and settings through
environment variables. For example:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
MODEL_PATH=/data/weights/Wan2.2-TI2V-5B-Diffusers \
bash examples/vllm_omni/wan/run_i2v.sh
```
