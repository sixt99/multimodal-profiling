#!/usr/bin/env bash
set -uo pipefail

# --------------------- MODIFY THIS SECTION ---------------------
# Every possible combination of these seven lists is tested.
MODELS=(
    "/data/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"
)
IMAGES=(
    "media/shanghai.png"
)
PROMPTS=(
    "Show Vladimir Putin dance a traditional Russian dance"
)
RESOLUTIONS=("480x832" "544x960" "704x1280")
NUM_FRAMES=(49 81 121 161)
INFERENCE_STEPS=(4 8 12 16)
WAN_INFERENCE_STEPS=(20 30 40 50)
FPS_VALUES=(24)
REPETITIONS="${REPETITIONS:-1}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-7}"
RUNNER="${RUNNER:-/opt/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py}"
ENABLE_MSPROF="${ENABLE_MSPROF:-false}"
ENABLE_TORCH_PROFILER="${ENABLE_TORCH_PROFILER:-false}"
VAE_USE_TILING="${VAE_USE_TILING:-true}"
ENABLE_CPU_OFFLOAD="${ENABLE_CPU_OFFLOAD:-true}"

# --------------------- DO NOT MODIFY BELOW ---------------------

for variable in ENABLE_MSPROF ENABLE_TORCH_PROFILER VAE_USE_TILING ENABLE_CPU_OFFLOAD SKIP_EXISTING; do
    value="${!variable}"
    if [[ "${value}" != true && "${value}" != false ]]; then
        echo "${variable} must be 'true' or 'false', got: ${value}" >&2
        exit 2
    fi
done
if [[ ! "${REPETITIONS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "REPETITIONS must be a positive integer, got: ${REPETITIONS}" >&2
    exit 2
fi
if [[ ! "${SEED}" =~ ^-?[0-9]+$ ]]; then
    echo "SEED must be an integer, got: ${SEED}" >&2
    exit 2
fi

if [[ "${ENABLE_MSPROF}" == true && "${ENABLE_TORCH_PROFILER}" == true ]]; then
    echo "ENABLE_MSPROF and ENABLE_TORCH_PROFILER cannot both be true." >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_SCRIPT="${SCRIPT_DIR}/run_i2v.py"

select_inference_steps() {
    local model_lower="${1,,}"
    if [[ "${model_lower}" == *wan* ]]; then
        SELECTED_INFERENCE_STEPS=("${WAN_INFERENCE_STEPS[@]}")
    else
        SELECTED_INFERENCE_STEPS=("${INFERENCE_STEPS[@]}")
    fi
}

RUNS_PER_STEP=$((
    ${#IMAGES[@]}
    * ${#PROMPTS[@]}
    * ${#RESOLUTIONS[@]}
    * ${#NUM_FRAMES[@]}
    * ${#FPS_VALUES[@]}
    * REPETITIONS
))
TOTAL_RUNS=0
for model in "${MODELS[@]}"; do
    select_inference_steps "${model}"
    TOTAL_RUNS=$((TOTAL_RUNS + RUNS_PER_STEP * ${#SELECTED_INFERENCE_STEPS[@]}))
done
RUN_NUMBER=0
FAILED_RUNS=0
COMPLETED_RUNS=0
SKIPPED_RUNS=0

echo "-------------------"
echo "Image-to-video benchmark sweep"
echo "  ASCEND_RT_VISIBLE_DEVICES: ${ASCEND_RT_VISIBLE_DEVICES}"
echo "  Models: ${#MODELS[@]}"
echo "  Images: ${#IMAGES[@]}"
echo "  Prompts: ${#PROMPTS[@]}"
echo "  Resolutions: ${RESOLUTIONS[*]}"
echo "  Frame counts: ${NUM_FRAMES[*]}"
echo "  Default inference steps: ${INFERENCE_STEPS[*]}"
echo "  Wan inference steps: ${WAN_INFERENCE_STEPS[*]}"
echo "  FPS values: ${FPS_VALUES[*]}"
echo "  Repetitions: ${REPETITIONS}"
echo "  Seed: ${SEED}"
echo "  Total runs: ${TOTAL_RUNS}"
echo "  Runner: ${RUNNER}"
echo "  msprof: ${ENABLE_MSPROF}"
echo "  torch profiler: ${ENABLE_TORCH_PROFILER}"
echo "  VAE tiling: ${VAE_USE_TILING}"
echo "  CPU offload: ${ENABLE_CPU_OFFLOAD}"
echo "  Skip existing completed runs: ${SKIP_EXISTING}"
echo "-------------------"
echo

for model in "${MODELS[@]}"; do
    select_inference_steps "${model}"
    for image in "${IMAGES[@]}"; do
        for prompt_index in "${!PROMPTS[@]}"; do
            prompt="${PROMPTS[$prompt_index]}"
            for resolution in "${RESOLUTIONS[@]}"; do
                height="${resolution%%x*}"
                width="${resolution##*x}"
                for num_frames in "${NUM_FRAMES[@]}"; do
                    for num_steps in "${SELECTED_INFERENCE_STEPS[@]}"; do
                        for fps in "${FPS_VALUES[@]}"; do
                            for ((repetition = 1; repetition <= REPETITIONS; repetition++)); do
                                RUN_NUMBER=$((RUN_NUMBER + 1))
                                run_label="$(basename "${model}") | $(basename "${image}") | prompt-$((prompt_index + 1)) | ${resolution} | frames-${num_frames} | steps-${num_steps} | fps-${fps} | repetition-${repetition}"

                                command=(
                                    python "${RUNNER_SCRIPT}"
                                    --model "${model}"
                                    --runner "${RUNNER}"
                                    --image "${image}"
                                    --prompt "${prompt}"
                                    --height "${height}"
                                    --width "${width}"
                                    --num-frames "${num_frames}"
                                    --num-inference-steps "${num_steps}"
                                    --fps "${fps}"
                                    --seed "${SEED}"
                                    --repetition "${repetition}"
                                )

                                [[ "${VAE_USE_TILING}" == true ]] && command+=(--vae-use-tiling)
                                [[ "${ENABLE_CPU_OFFLOAD}" == true ]] && command+=(--enable-cpu-offload)
                                [[ "${ENABLE_MSPROF}" == true ]] && command+=(--msprof)
                                [[ "${ENABLE_TORCH_PROFILER}" == true ]] && command+=(--torch-profiler)
                                [[ "${SKIP_EXISTING}" == true ]] && command+=(--skip-existing)

                                echo "[${RUN_NUMBER}/${TOTAL_RUNS}] ${run_label}"
                                "${command[@]}"
                                return_code=$?
                                case "${return_code}" in
                                    0)
                                        COMPLETED_RUNS=$((COMPLETED_RUNS + 1))
                                        echo "Completed: ${run_label}"
                                        ;;
                                    3)
                                        SKIPPED_RUNS=$((SKIPPED_RUNS + 1))
                                        echo "Skipped: ${run_label}"
                                        ;;
                                    *)
                                        echo "FAILED: ${run_label}" >&2
                                        FAILED_RUNS=$((FAILED_RUNS + 1))
                                        ;;
                                esac
                                echo
                            done
                        done
                    done
                done
            done
        done
    done
done

if (( FAILED_RUNS > 0 )); then
    echo "Sweep finished: ${COMPLETED_RUNS} completed, ${SKIPPED_RUNS} skipped, ${FAILED_RUNS} failed (${TOTAL_RUNS} total)." >&2
    exit 1
fi

echo "Sweep completed successfully: ${COMPLETED_RUNS} completed, ${SKIPPED_RUNS} skipped (${TOTAL_RUNS} total)."
