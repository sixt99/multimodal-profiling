#!/usr/bin/env bash
set -uo pipefail

# --------------------- MODIFY THIS SECTION ---------------------
# Every possible combination of these six lists is tested.
MODELS=(
    "/workspace/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"
)
IMAGES=(
    "media/shanghai.png"
)
PROMPTS=(
    "Show Vladimir Putin dance a traditional Russian dance"
)
NUM_FRAMES=(49 81 121)
INFERENCE_STEPS=(4 8 12)
FPS_VALUES=(24)

export ASCEND_RT_VISIBLE_DEVICES="4"
RUNNER="/vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py"
ENABLE_MSPROF=false
VAE_USE_TILING=true
ENABLE_CPU_OFFLOAD=true

# --------------------- DO NOT MODIFY BELOW ---------------------

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_SCRIPT="${SCRIPT_DIR}/run_i2v.py"
TOTAL_RUNS=$((
    ${#MODELS[@]}
    * ${#IMAGES[@]}
    * ${#PROMPTS[@]}
    * ${#NUM_FRAMES[@]}
    * ${#INFERENCE_STEPS[@]}
    * ${#FPS_VALUES[@]}
))
RUN_NUMBER=0
FAILED_RUNS=0

echo "-------------------"
echo "Image-to-video benchmark sweep"
echo "  ASCEND_RT_VISIBLE_DEVICES: ${ASCEND_RT_VISIBLE_DEVICES}"
echo "  Models: ${#MODELS[@]}"
echo "  Images: ${#IMAGES[@]}"
echo "  Prompts: ${#PROMPTS[@]}"
echo "  Frame counts: ${NUM_FRAMES[*]}"
echo "  Inference steps: ${INFERENCE_STEPS[*]}"
echo "  FPS values: ${FPS_VALUES[*]}"
echo "  Total runs: ${TOTAL_RUNS}"
echo "  msprof: ${ENABLE_MSPROF}"
echo "-------------------"
echo

for model in "${MODELS[@]}"; do
    for image in "${IMAGES[@]}"; do
        for prompt_index in "${!PROMPTS[@]}"; do
            prompt="${PROMPTS[$prompt_index]}"
            for num_frames in "${NUM_FRAMES[@]}"; do
                for num_steps in "${INFERENCE_STEPS[@]}"; do
                    for fps in "${FPS_VALUES[@]}"; do
                        RUN_NUMBER=$((RUN_NUMBER + 1))
                        run_label="$(basename "${model}") | $(basename "${image}") | prompt-$((prompt_index + 1)) | frames-${num_frames} | steps-${num_steps} | fps-${fps}"

                        command=(
                            python "${RUNNER_SCRIPT}"
                            --model "${model}"
                            --runner "${RUNNER}"
                            --image "${image}"
                            --prompt "${prompt}"
                            --num-frames "${num_frames}"
                            --num-inference-steps "${num_steps}"
                            --fps "${fps}"
                        )

                        [[ "${VAE_USE_TILING}" == true ]] && command+=(--vae-use-tiling)
                        [[ "${ENABLE_CPU_OFFLOAD}" == true ]] && command+=(--enable-cpu-offload)
                        [[ "${ENABLE_MSPROF}" == true ]] && command+=(--msprof)

                        echo "[${RUN_NUMBER}/${TOTAL_RUNS}] ${run_label}"
                        if "${command[@]}"; then
                            echo "Completed: ${run_label}"
                        else
                            echo "FAILED: ${run_label}" >&2
                            FAILED_RUNS=$((FAILED_RUNS + 1))
                        fi
                        echo
                    done
                done
            done
        done
    done
done

if (( FAILED_RUNS > 0 )); then
    echo "Sweep finished with ${FAILED_RUNS}/${TOTAL_RUNS} failed runs." >&2
    exit 1
fi

echo "Sweep completed successfully: ${TOTAL_RUNS}/${TOTAL_RUNS} runs."
