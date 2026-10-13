#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

curl --fail-with-body --show-error \
  -X POST "${SERVER_URL:-http://localhost:8099/v1/videos}" \
  -F "prompt=${PROMPT:-A white cat wearing sunglasses sits calmly on a surfboard at a sunny beach.}" \
  -F "size=${SIZE:-720x1280}" \
  -F "fps=${FPS:-12}" \
  -F "num_frames=${NUM_FRAMES:-100}" \
  -F "guidance_scale=${GUIDANCE_SCALE:-5.0}" \
  -F "flow_shift=${FLOW_SHIFT:-5.0}" \
  -F "num_inference_steps=${NUM_INFERENCE_STEPS:-40}" \
  -F "enable_frame_interpolation=${ENABLE_FRAME_INTERPOLATION:-true}" \
  -F "frame_interpolation_exp=${FRAME_INTERPOLATION_EXP:-1}" \
  -F "frame_interpolation_scale=${FRAME_INTERPOLATION_SCALE:-1.0}" \
  -F "frame_interpolation_model_path=${FRAME_INTERPOLATION_MODEL_PATH:-/data/weights/RIFE-4.22.lite}" \
  -F "seed=${SEED:-42}"
