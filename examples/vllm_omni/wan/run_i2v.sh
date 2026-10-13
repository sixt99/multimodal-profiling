#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
DEFAULT_PROMPT="At midnight, Shanghai's skyscrapers come alive and dance flamenco."

python3 "${SCRIPT_DIR}/image_to_video.py" \
  --model "${MODEL_PATH:-/data/weights/Wan2.2-TI2V-5B-Diffusers}" \
  --image "${IMAGE_PATH:-media/shanghai.png}" \
  --prompt "${PROMPT:-${DEFAULT_PROMPT}}" \
  --negative-prompt "${NEGATIVE_PROMPT:-blurry, low quality, distorted}" \
  --height "${HEIGHT:-480}" \
  --width "${WIDTH:-832}" \
  --num-frames "${NUM_FRAMES:-49}" \
  --num-inference-steps "${NUM_INFERENCE_STEPS:-40}" \
  --guidance-scale "${GUIDANCE_SCALE:-5.0}" \
  --flow-shift "${FLOW_SHIFT:-5.0}" \
  --seed "${SEED:-42}" \
  --fps "${FPS:-16}" \
  --vae-use-tiling \
  --enable-cpu-offload \
  --output "${OUTPUT_PATH:-experiments/wan_i2v.mp4}"
