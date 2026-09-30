#!/usr/bin/env bash
set -e

REL=examples/offline_inference/image_to_video/image_to_video.py

# Find vllm-omni: env var -> /opt/vllm-omni -> search the filesystem
if [ -f "${VLLM_OMNI_DIR:-/opt/vllm-omni}/$REL" ]; then
  SCRIPT="${VLLM_OMNI_DIR:-/opt/vllm-omni}/$REL"
else
  SCRIPT=$(find / -path "*/$REL" -not -path "/proc/*" 2>/dev/null | head -n1)
fi

[ -n "$SCRIPT" ] || { echo "vllm-omni not found, set VLLM_OMNI_DIR" >&2; exit 1; }
echo "Using: $SCRIPT"

python "$SCRIPT" \
  --model /workspace/weights/Wan2.2-TI2V-5B-Diffusers \
  --image /workspace/input.jpg \
  --prompt "A cat walking through a sunlit garden, cinematic" \
  --negative_prompt "blurry, low quality, distorted" \
  --height 704 \
  --width 1280 \
  --num_frames 49 \
  --num_inference_steps 40 \
  --guidance_scale 5.0 \
  --seed 42 \
  --fps 24 \
  --output /workspace/output_i2v.mp4