#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"

vllm serve "${MODEL_PATH:-/data/weights/Wan2.2-T2V-A14B-Diffusers}" \
  --omni \
  --port "${PORT:-8099}" \
  --usp "${USP:-8}" \
  --use-hsdp \
  --enforce-eager \
  --log-stats \
  --vae-patch-parallel-size "${VAE_PATCH_PARALLEL_SIZE:-8}" \
  --vae-use-tiling
