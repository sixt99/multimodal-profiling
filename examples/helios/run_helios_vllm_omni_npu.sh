#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-helios-omni18-ipc-exp}"
VLLM_OMNI_REPO="${VLLM_OMNI_REPO:-/workspace/vllm-omni}"
MODEL_PATH="${MODEL_PATH:-/data/weights/Helios-Distilled}"
OUTPUT_PATH="${OUTPUT_PATH:-/workspace/output_helios_omni/helios_omni.mp4}"
PROMPT="${PROMPT:-A cat dressed as a medieval Japan samurai, caressing its own head with a smart expression.}"
NUM_FRAMES="${NUM_FRAMES:-165}"
FPS="${FPS:-16}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.0}"
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"

docker exec -i \
  -e ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES}" \
  -e VLLM_OMNI_TARGET_DEVICE=npu \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e TASK_QUEUE_ENABLE=1 \
  -e OMP_NUM_THREADS=1 \
  -e PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:128 \
  -e VLLM_OMNI_REPO="${VLLM_OMNI_REPO}" \
  -e MODEL_PATH="${MODEL_PATH}" \
  -e OUTPUT_PATH="${OUTPUT_PATH}" \
  -e PROMPT="${PROMPT}" \
  -e NUM_FRAMES="${NUM_FRAMES}" \
  -e FPS="${FPS}" \
  -e GUIDANCE_SCALE="${GUIDANCE_SCALE}" \
  "${CONTAINER_NAME}" \
  bash -lc "
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || true
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=\"\$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/\$(uname -i)-linux/devlib\"
cd \"\$VLLM_OMNI_REPO\"
mkdir -p \"\$(dirname \"\$OUTPUT_PATH\")\"
python3 -u examples/offline_inference/helios/end2end.py \
  --model \"\$MODEL_PATH\" \
  --sample-type t2v \
  --prompt \"\$PROMPT\" \
  --num-frames \"\$NUM_FRAMES\" \
  --fps \"\$FPS\" \
  --guidance-scale \"\$GUIDANCE_SCALE\" \
  --is-enable-stage2 \
  --pyramid-num-inference-steps-list 2 2 2 \
  --is-amplify-first-chunk \
  --vae-use-slicing \
  --vae-use-tiling \
  --enable-layerwise-offload \
  --enforce-eager \
  --output \"\$OUTPUT_PATH\"
"
