#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

python3 "${SCRIPT_DIR}/text_to_video.py" \
  --model "${MODEL_PATH:-/data/weights/Wan2.2-T2V-A14B-Diffusers}" \
  --prompt "${PROMPT:-A serene lakeside sunrise with mist over the water.}" \
  --height "${HEIGHT:-720}" \
  --width "${WIDTH:-1280}" \
  --num-frames "${NUM_FRAMES:-81}" \
  --num-inference-steps "${NUM_INFERENCE_STEPS:-40}" \
  --guidance-scale "${GUIDANCE_SCALE:-4.0}" \
  --guidance-scale-high "${GUIDANCE_SCALE_HIGH:-3.0}" \
  --flow-shift "${FLOW_SHIFT:-5.0}" \
  --fps "${FPS:-16}" \
  --vae-use-tiling \
  --enable-cpu-offload \
  --output "${OUTPUT_PATH:-experiments/wan_t2v.mp4}"
