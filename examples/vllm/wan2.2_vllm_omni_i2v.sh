#!/usr/bin/env bash
set -e

python examples/vllm/wan/image_to_video.py \
  --model /workspace/weights/Wan2.2-TI2V-5B-Diffusers \
  --image media/shanghai.png \
  --prompt "A cat walking through a sunlit garden, cinematic" \
  --negative-prompt "blurry, low quality, distorted" \
  --height 704 \
  --width 1280 \
  --num-frames 49 \
  --num-inference-steps 40 \
  --guidance-scale 5.0 \
  --flow-shift 5.0 \
  --seed 42 \
  --fps 24 \
  --output /workspace/output_i2v.mp4
