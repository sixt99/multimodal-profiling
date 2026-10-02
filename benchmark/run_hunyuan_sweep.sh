#!/usr/bin/env bash
set -uo pipefail

# Edit this section to configure the sweep.
# Every frame count is tested with every inference-step count.

NPU_DEVICE="4"

NUM_FRAMES=(49 81 121)
INFERENCE_STEPS=(4 8 12)

MODEL="/workspace/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"
RUNNER="/vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py"
IMAGE="media/shanghai.png"
PROMPT="Show Vladimir Putin dance a traditional Russian dance"
FRAME_RATE="24"
FPS="24"

# Set to true to collect msprof data for every run.
ENABLE_MSPROF=false

VAE_USE_TILING=true
ENABLE_CPU_OFFLOAD=true

# Execution. No changes should normally be needed below this line.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_SCRIPT="${SCRIPT_DIR}/run_hunyuan_i2v.py"
TOTAL_RUNS=$(( ${#NUM_FRAMES[@]} * ${#INFERENCE_STEPS[@]} ))
RUN_NUMBER=0
FAILED_RUNS=0

echo "-------------------"
echo "Hunyuan benchmark sweep"
echo "  NPU device: ${NPU_DEVICE}"
echo "  Frame counts: ${NUM_FRAMES[*]}"
echo "  Inference steps: ${INFERENCE_STEPS[*]}"
echo "  Total runs: ${TOTAL_RUNS}"
echo "  msprof: ${ENABLE_MSPROF}"
echo "-------------------"
echo

for num_frames in "${NUM_FRAMES[@]}"; do
    for num_steps in "${INFERENCE_STEPS[@]}"; do
        RUN_NUMBER=$((RUN_NUMBER + 1))
        run_name="hunyuan_frames-${num_frames}_steps-${num_steps}"

        command=(
            python "${RUNNER_SCRIPT}"
            --model "${MODEL}"
            --runner "${RUNNER}"
            --image "${IMAGE}"
            --prompt "${PROMPT}"
            --num-frames "${num_frames}"
            --num-inference-steps "${num_steps}"
            --frame-rate "${FRAME_RATE}"
            --fps "${FPS}"
            --run-name "${run_name}"
        )

        [[ "${VAE_USE_TILING}" == true ]] && command+=(--vae-use-tiling)
        [[ "${ENABLE_CPU_OFFLOAD}" == true ]] && command+=(--enable-cpu-offload)
        [[ "${ENABLE_MSPROF}" == true ]] && command+=(--msprof)

        echo "[${RUN_NUMBER}/${TOTAL_RUNS}] ${run_name}"
        if ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICE}" "${command[@]}"; then
            echo "Completed: ${run_name}"
        else
            echo "FAILED: ${run_name}" >&2
            FAILED_RUNS=$((FAILED_RUNS + 1))
        fi
        echo
    done
done

if (( FAILED_RUNS > 0 )); then
    echo "Sweep finished with ${FAILED_RUNS}/${TOTAL_RUNS} failed runs." >&2
    exit 1
fi

echo "Sweep completed successfully: ${TOTAL_RUNS}/${TOTAL_RUNS} runs."
