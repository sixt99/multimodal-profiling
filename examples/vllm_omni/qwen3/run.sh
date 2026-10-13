#!/usr/bin/env bash
set -euo pipefail

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SOC_VERSION="${SOC_VERSION:-ascend910b4}"
export PYTHONUNBUFFERED=1
#source /usr/local/Ascend/ascend-toolkit/set_env.sh
#export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:${LD_PRELOAD:-}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/qwen3}"
mkdir -p "${OUTPUT_DIR}"
python3 -u "${SCRIPT_DIR}/end2end.py" \
    --model-path "${MODEL_PATH:-/data/weights/Qwen3-Omni-30B-A3B-Instruct}" \
    --query-type "${QUERY_TYPE:-text}" \
    --output-dir "${OUTPUT_DIR}" \
    --stage-init-timeout "${STAGE_INIT_TIMEOUT:-600}" \
    --init-timeout "${INIT_TIMEOUT:-1200}" \
    --log-stats
