#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-helios-conv3d_ops_nn-mounted-exp}"
HELIOS_REPO="${HELIOS_REPO:-/workspace/Helios-conv3d_ops_nn-prepared}"
MODEL_PATH="${MODEL_PATH:-/data/weights/Helios-Distilled}"
TRANSFORMER_PATH="${TRANSFORMER_PATH:-$MODEL_PATH}"
OUTPUT_FOLDER="${OUTPUT_FOLDER:-/workspace/output_helios/conv3d_ops_nn_cli}"
PROMPT="${PROMPT:-A fish is swimming in a small bowl.}"
NUM_FRAMES="${NUM_FRAMES:-33}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.0}"
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"

docker exec -i \
  -e ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES}" \
  -e HELIOS_REPO="${HELIOS_REPO}" \
  -e MODEL_PATH="${MODEL_PATH}" \
  -e TRANSFORMER_PATH="${TRANSFORMER_PATH}" \
  -e OUTPUT_FOLDER="${OUTPUT_FOLDER}" \
  -e PROMPT="${PROMPT}" \
  -e NUM_FRAMES="${NUM_FRAMES}" \
  -e GUIDANCE_SCALE="${GUIDANCE_SCALE}" \
  "${CONTAINER_NAME}" \
  bash -lc "
set -euo pipefail
source /usr/local/Ascend/cann-8.5.1/set_env.sh >/dev/null 2>&1 || true
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1 || true
cd \"\$HELIOS_REPO\"
mkdir -p \"\$OUTPUT_FOLDER\"
python3 -u infer_helios.py \
  --base_model_path \"\$MODEL_PATH\" \
  --transformer_path \"\$TRANSFORMER_PATH\" \
  --prompt \"\$PROMPT\" \
  --num_frames \"\$NUM_FRAMES\" \
  --guidance_scale \"\$GUIDANCE_SCALE\" \
  --sample_type t2v \
  --is_enable_stage2 \
  --pyramid_num_inference_steps_list 2 2 2 \
  --enable_compile \
  --output_folder \"\$OUTPUT_FOLDER\"
"
