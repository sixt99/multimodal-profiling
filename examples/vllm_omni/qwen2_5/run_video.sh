#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2}"
MODEL_PATH="${MODEL_PATH:-/data/weights/Qwen2.5-Omni-7B}"
VIDEO_PATH="${VIDEO_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/qwen2_5}"

command=(
    python3 "${SCRIPT_DIR}/end2end.py"
    --model_path "${MODEL_PATH}"
    --query-type use_video
    --output-wav "${OUTPUT_DIR}"
)
[[ -n "${VIDEO_PATH}" ]] && command+=(--video-path "${VIDEO_PATH}")
"${command[@]}"
