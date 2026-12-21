#!/usr/bin/env bash
set -euo pipefail

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"

VLLM_WORKSPACE="${VLLM_WORKSPACE:-/vllm-workspace}"
RUNNER="${RUNNER:-$VLLM_WORKSPACE/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py}"
MODEL_PATH="${MODEL_PATH:-/data/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled}"
IMAGE_PATH="${IMAGE_PATH:-media/shanghai.png}"
OUTPUT_PATH="${OUTPUT_PATH:-experiments/hunyuan_vllm_omni_i2v.mp4}"
DEFAULT_PROMPT="At midnight, Shanghai's skyscrapers come alive and dance flamenco."
PROMPT="${PROMPT:-${DEFAULT_PROMPT}}"

mkdir -p "$(dirname -- "${OUTPUT_PATH}")"
python3 "${RUNNER}" \
    --model "${MODEL_PATH}" \
    --image "${IMAGE_PATH}" \
    --prompt "${PROMPT}" \
    --num-inference-steps "${NUM_INFERENCE_STEPS:-12}" \
    --vae-use-tiling \
    --enable-cpu-offload \
    --num-frames "${NUM_FRAMES:-41}" \
    --frame-rate "${FPS:-24}" \
    --fps "${FPS:-24}" \
    --output "${OUTPUT_PATH}"
