#!/usr/bin/env bash
set -uo pipefail
artifact_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
cd -- "$artifact_dir/../.." || exit 1
repo_dir="$PWD"

# --------------------- MODIFY THIS SECTION ---------------------
# Runtime overrides can be placed before the launch command:
#   - REPETITIONS=1
#   - SEED=42
#   - SKIP_EXISTING=1 (0 or 1)
#   - FCONV_SOURCE_PATH=/path/to/ops-nn-fconv-9.1.0
#   - MODEL_DIR=/data/weights
#   - COMMIT_LABEL=<commit> (Fconv runs only)
#   - FCONV_ENABLE="0 1" (ordered modes; default runs baseline, then Fconv)
#   - ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 (one experiment at a time per NPU)
#   - VLLM_WORKSPACE=/vllm-workspace
#   - RUNNER=$VLLM_WORKSPACE/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py
#   - ENABLE_MSPROF=0 (0 or 1)
#   - ENABLE_TORCH_PROFILER=0 (0 or 1)
#   - KEEP_MSPROF_OUTPUT=0 (0 or 1)
#   - VAE_USE_TILING=1 (0 or 1)
#   - VAE_DTYPE=fp32 (fp32 or bf16; unset means fp32)
#   - ENABLE_CPU_OFFLOAD=1 (0 or 1)
# Each configuration runs every FCONV_ENABLE mode consecutively on the same NPU.
# A single value (0 or 1) still runs only that implementation.

REPETITIONS="${REPETITIONS:-1}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$repo_dir/../ops-nn-fconv-9.1.0}"
FCONV_ENABLE="${FCONV_ENABLE-0 1}"
read -r -a FCONV_MODES <<< "${FCONV_ENABLE}"
# Keep setup/metadata Python processes on the native path. Workers set this for
# each experiment immediately before launching it.
export FCONV_ENABLE=0
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
VLLM_WORKSPACE="${VLLM_WORKSPACE:-/vllm-workspace}"
RUNNER="${RUNNER:-$VLLM_WORKSPACE/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py}"
ENABLE_MSPROF="${ENABLE_MSPROF:-1}"
ENABLE_TORCH_PROFILER="${ENABLE_TORCH_PROFILER:-0}"
KEEP_MSPROF_OUTPUT="${KEEP_MSPROF_OUTPUT:-0}"
VAE_USE_TILING="${VAE_USE_TILING:-1}"
export VAE_DTYPE="${VAE_DTYPE:-fp32}"
VAE_DTYPE="${VAE_DTYPE,,}"
export VAE_DTYPE
ENABLE_CPU_OFFLOAD="${ENABLE_CPU_OFFLOAD:-1}"

if [[ "${VAE_DTYPE}" != "fp32" && "${VAE_DTYPE}" != "bf16" ]]; then
    echo "VAE_DTYPE must be fp32 or bf16, got: ${VAE_DTYPE}" >&2
    exit 2
fi

# Every possible combination of each model's selected parameter lists is tested.
MODEL_DIR="${MODEL_DIR:-/data/weights}"
MODELS=(
    "$MODEL_DIR/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"
    "$MODEL_DIR/SANA-Video_2B_480p_diffusers"
    "$MODEL_DIR/Wan2.1-VACE-1.3B-diffusers"
    "$MODEL_DIR/Wan2.2-TI2V-5B-Diffusers"
)
IMAGES=(
    "media/shanghai.png"
)
PROMPTS=(
    "At midnight, Shanghai's skyscrapers come alive and dance flamenco."
)

configure_model() {
    # Shared approximately-480p landscape, portrait, 3:2, 4:3, 3:4, and
    # square geometries. Every dimension is divisible by 16.
    MODEL_RESOLUTIONS=(
        "480x832" "832x480"
        "512x768"
        "576x768" "768x576"
        "640x640"
    )
    MODEL_NUM_FRAMES=(33 49 81 121)

    # Defaults prevent values from a previous model leaking into the next one.
    MODEL_PROFILE="default"
    MODEL_CLASS_NAME=""
    MODEL_NEGATIVE_PROMPT=""
    MODEL_EXTRA_BODY=""
    MODEL_INFERENCE_STEPS=(30 40 50)
    MODEL_GUIDANCE_SCALE=""
    MODEL_GUIDANCE_SCALE_HIGH=""
    MODEL_FLOW_SHIFT=""
    MODEL_BOUNDARY_RATIO=""
    MODEL_FPS_VALUES=(24)

    local model_lower="${1,,}"
    case "${model_lower}" in
        *hunyuanvideo-1.5-diffusers-480p_i2v_step_distilled*)
            MODEL_PROFILE="HunyuanVideo-1.5 480p I2V step-distilled"
            MODEL_INFERENCE_STEPS=(4 8 12)
            MODEL_GUIDANCE_SCALE="1.0"
            MODEL_FLOW_SHIFT="7.0"
            MODEL_FPS_VALUES=(24)
            ;;
        *wan2.1-vace-1.3b-diffusers*)
            MODEL_PROFILE="Wan2.1 VACE 1.3B I2V"
            # All temporal lengths satisfy Wan's 4k+1 frame requirement. The
            # first two expose scaling behavior; 81 frames is the reference.
            MODEL_NUM_FRAMES=(33 49 81)
            MODEL_INFERENCE_STEPS=(30 50)
            MODEL_GUIDANCE_SCALE="5.0"
            MODEL_FLOW_SHIFT="5.0"
            MODEL_FPS_VALUES=(16)
            ;;
        *wan*)
            MODEL_PROFILE="Wan2.2 video generation"
            MODEL_INFERENCE_STEPS=(30 40 50)
            MODEL_GUIDANCE_SCALE="5.0"
            MODEL_GUIDANCE_SCALE_HIGH="6.0"
            MODEL_FLOW_SHIFT="12.0"
            MODEL_BOUNDARY_RATIO="0.875"
            MODEL_FPS_VALUES=(16)
            ;;
        *sana-video_2b_480p_diffusers*)
            MODEL_PROFILE="SANA-Video 2B 480p I2V"
            # SANA is trained with multi-scale 480p geometry. Keep the shared
            # geometry matrix, but limit temporal/step combinations to a short
            # profiling case and the official 81-frame, 50-step reference.
            MODEL_NUM_FRAMES=(33 81)
            MODEL_INFERENCE_STEPS=(30 50)
            MODEL_GUIDANCE_SCALE="6.0"
            MODEL_FPS_VALUES=(16)
            MODEL_CLASS_NAME="SanaImageToVideoPipeline"
            MODEL_NEGATIVE_PROMPT="blurry, low quality, temporal artifacts"
            MODEL_EXTRA_BODY='{"motion_score": 30}'
            ;;
    esac
}
# --------------------- DO NOT MODIFY BELOW ---------------------

print_model_configuration() {
    echo "  $(basename "$1")"
    echo "    Profile: ${MODEL_PROFILE}"
    echo "    Pipeline class: ${MODEL_CLASS_NAME:-checkpoint default}"
    echo "    Resolutions: ${MODEL_RESOLUTIONS[*]}"
    echo "    Frame counts: ${MODEL_NUM_FRAMES[*]}"
    echo "    Inference steps: ${MODEL_INFERENCE_STEPS[*]}"
    echo "    Guidance scale: ${MODEL_GUIDANCE_SCALE:-runner default}"
    echo "    High-noise guidance scale: ${MODEL_GUIDANCE_SCALE_HIGH:-not set}"
    echo "    Flow shift: ${MODEL_FLOW_SHIFT:-runner default}"
    echo "    Boundary ratio: ${MODEL_BOUNDARY_RATIO:-not set}"
    echo "    FPS: ${MODEL_FPS_VALUES[*]}"
    echo "    Extra body: ${MODEL_EXTRA_BODY:-not set}"
}

BOOLEAN_VARIABLES=(
    ENABLE_MSPROF
    ENABLE_TORCH_PROFILER
    KEEP_MSPROF_OUTPUT
    VAE_USE_TILING
    ENABLE_CPU_OFFLOAD
    SKIP_EXISTING
)
for variable in "${BOOLEAN_VARIABLES[@]}"; do
    value="${!variable}"
    if [[ "${value}" != 0 && "${value}" != 1 ]]; then
        echo "${variable} must be 0 or 1, got: ${value}" >&2
        exit 2
    fi
done
if (( ${#FCONV_MODES[@]} == 0 )); then
    echo "FCONV_ENABLE must contain at least one mode (0 or 1)" >&2
    exit 2
fi
declare -A seen_fconv_modes=()
for mode in "${FCONV_MODES[@]}"; do
    if [[ "${mode}" != 0 && "${mode}" != 1 ]]; then
        echo "FCONV_ENABLE modes must be 0 or 1, got: ${mode}" >&2
        exit 2
    fi
    if [[ -n "${seen_fconv_modes[$mode]:-}" ]]; then
        echo "Duplicate FCONV_ENABLE mode: ${mode}" >&2
        exit 2
    fi
    seen_fconv_modes[$mode]=1
done
if [[ "${KEEP_MSPROF_OUTPUT}" == 1 && "${ENABLE_MSPROF}" != 1 ]]; then
    echo "KEEP_MSPROF_OUTPUT=1 requires ENABLE_MSPROF=1" >&2
    exit 2
fi
if [[ ! "${REPETITIONS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "REPETITIONS must be a positive integer, got: ${REPETITIONS}" >&2
    exit 2
fi
if [[ "${ENABLE_MSPROF}" == 1 && "${ENABLE_TORCH_PROFILER}" == 1 ]]; then
    echo "ENABLE_MSPROF and ENABLE_TORCH_PROFILER cannot both be 1" >&2
    exit 2
fi

# Each worker sees exactly one physical NPU. Reject duplicates to avoid oversubscription.
if [[ ! "${ASCEND_RT_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "ASCEND_RT_VISIBLE_DEVICES must be a comma-separated list of NPU IDs" >&2
    exit 2
fi
IFS=',' read -r -a NPU_DEVICES <<< "${ASCEND_RT_VISIBLE_DEVICES}"
declare -A seen_devices=()
for device in "${NPU_DEVICES[@]}"; do
    device=$((10#${device}))
    if [[ -n "${seen_devices[$device]:-}" ]]; then
        echo "Duplicate NPU ID: ${device}" >&2
        exit 2
    fi
    seen_devices[$device]=1
done

FCONV_BUILD_COMMIT=""
if [[ -n "${seen_fconv_modes[1]:-}" ]]; then
    if ! git -C "${FCONV_SOURCE_PATH}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        echo "Fconv source path is not a Git checkout: ${FCONV_SOURCE_PATH}" >&2
        exit 2
    fi
    FCONV_BUILD_COMMIT="$(git -C "${FCONV_SOURCE_PATH}" rev-parse HEAD)"
fi
unset FCONV_GIT_COMMIT

RUNNER_SCRIPT="$repo_dir/benchmark/run_i2v.py"
# Freeze the Fconv label once; conv3d_ops_nn runs always use experiments_conv3d_ops_nn_inference.
if [[ -n "${seen_fconv_modes[1]:-}" ]]; then
    # This metadata process must not load the bridge or capture its stdout logs.
    if ! COMMIT_LABEL="$(FCONV_ENABLE=0 python3 "$artifact_dir/paths.py")"; then
        exit 2
    fi
    export COMMIT_LABEL
    export PYTHONPATH="$repo_dir/fconv${PYTHONPATH:+:${PYTHONPATH}}"
    # Both modes in a paired run must use the same allocator configuration.
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
fi

TOTAL_RUNS=0
for model in "${MODELS[@]}"; do
    configure_model "${model}"
    TOTAL_RUNS=$((
        TOTAL_RUNS
        + ${#IMAGES[@]}
        * ${#PROMPTS[@]}
        * ${#MODEL_RESOLUTIONS[@]}
        * ${#MODEL_NUM_FRAMES[@]}
        * ${#MODEL_INFERENCE_STEPS[@]}
        * ${#MODEL_FPS_VALUES[@]}
        * REPETITIONS
    ))
done
TOTAL_CONFIGURATIONS="${TOTAL_RUNS}"
TOTAL_RUNS=$((TOTAL_CONFIGURATIONS * ${#FCONV_MODES[@]}))
RUN_NUMBER=0
FAILED_RUNS=0
COMPLETED_RUNS=0
SKIPPED_RUNS=0

echo "-------------------"
echo "Image-to-video inference"
echo "  ASCEND_RT_VISIBLE_DEVICES: ${ASCEND_RT_VISIBLE_DEVICES}"
echo "  Models: ${#MODELS[@]}"
echo "  Images: ${#IMAGES[@]}"
echo "  Prompts: ${#PROMPTS[@]}"
echo "  Model configurations:"
for model in "${MODELS[@]}"; do
    configure_model "${model}"
    print_model_configuration "${model}"
done
echo "  Repetitions: ${REPETITIONS}"
echo "  Seed: ${SEED}"
echo "  Total runs: ${TOTAL_RUNS}"
echo "  Runner: ${RUNNER}"
echo "  msprof: ${ENABLE_MSPROF}"
echo "  Keep complete msprof output: ${KEEP_MSPROF_OUTPUT}"
echo "  torch profiler: ${ENABLE_TORCH_PROFILER}"
echo "  VAE tiling: ${VAE_USE_TILING}"
echo "  VAE dtype: ${VAE_DTYPE}"
echo "  CPU offload: ${ENABLE_CPU_OFFLOAD}"
echo "  FCONV_ENABLE modes (innermost): ${FCONV_MODES[*]}"
echo "  Fconv source: ${FCONV_SOURCE_PATH}"
echo "  Fconv commit: ${FCONV_BUILD_COMMIT:-disabled}"
echo "  Skip existing completed runs: ${SKIP_EXISTING}"
echo "-------------------"
echo

run_worker() {
local worker_index="$1"
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES[$worker_index]}"
local RUN_NUMBER=0 FAILED_RUNS=0 COMPLETED_RUNS=0 SKIPPED_RUNS=0
for model in "${MODELS[@]}"; do
    configure_model "${model}"
    for image in "${IMAGES[@]}"; do
        for prompt_index in "${!PROMPTS[@]}"; do
            prompt="${PROMPTS[$prompt_index]}"
            for resolution in "${MODEL_RESOLUTIONS[@]}"; do
                height="${resolution%%x*}"
                width="${resolution##*x}"
                for num_frames in "${MODEL_NUM_FRAMES[@]}"; do
                    for num_steps in "${MODEL_INFERENCE_STEPS[@]}"; do
                        for fps in "${MODEL_FPS_VALUES[@]}"; do
                            for ((repetition = 1; repetition <= REPETITIONS; repetition++)); do
                                RUN_NUMBER=$((RUN_NUMBER + 1))
                                (( (RUN_NUMBER - 1) % ${#NPU_DEVICES[@]} == worker_index )) || continue
                                run_label="$(basename "${model}") | $(basename "${image}") | prompt-$((prompt_index + 1)) | ${resolution} | frames-${num_frames} | steps-${num_steps} | fps-${fps} | repetition-${repetition}"

                                command=(
                                    python3 "${RUNNER_SCRIPT}"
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
                                    --remove-incomplete
                                )

                                [[ -n "${MODEL_GUIDANCE_SCALE}" ]] && command+=(--guidance-scale "${MODEL_GUIDANCE_SCALE}")
                                [[ -n "${MODEL_CLASS_NAME}" ]] && command+=(--model-class-name "${MODEL_CLASS_NAME}")
                                [[ -n "${MODEL_NEGATIVE_PROMPT}" ]] && command+=(--negative-prompt "${MODEL_NEGATIVE_PROMPT}")
                                [[ -n "${MODEL_EXTRA_BODY}" ]] && command+=(--extra-body "${MODEL_EXTRA_BODY}")
                                [[ -n "${MODEL_GUIDANCE_SCALE_HIGH}" ]] && command+=(--guidance-scale-high "${MODEL_GUIDANCE_SCALE_HIGH}")
                                [[ -n "${MODEL_FLOW_SHIFT}" ]] && command+=(--flow-shift "${MODEL_FLOW_SHIFT}")
                                [[ -n "${MODEL_BOUNDARY_RATIO}" ]] && command+=(--boundary-ratio "${MODEL_BOUNDARY_RATIO}")
                                [[ "${VAE_USE_TILING}" == 1 ]] && command+=(--vae-use-tiling)
                                [[ "${ENABLE_CPU_OFFLOAD}" == 1 ]] && command+=(--enable-cpu-offload)
                                [[ "${ENABLE_MSPROF}" == 1 ]] && command+=(--msprof)
                                [[ "${KEEP_MSPROF_OUTPUT}" == 1 ]] && command+=(--keep-msprof-output)
                                [[ "${ENABLE_TORCH_PROFILER}" == 1 ]] && command+=(--torch-profiler)
                                [[ "${SKIP_EXISTING}" == 1 ]] && command+=(--skip-existing)

                                for mode_index in "${!FCONV_MODES[@]}"; do
                                    export FCONV_ENABLE="${FCONV_MODES[$mode_index]}"
                                    if [[ "${FCONV_ENABLE}" == 1 ]]; then
                                        experiments_dir="$artifact_dir/experiments_${COMMIT_LABEL}_inference"
                                        export FCONV_GIT_COMMIT="${FCONV_BUILD_COMMIT}"
                                    else
                                        experiments_dir="$artifact_dir/experiments_conv3d_ops_nn_inference"
                                        unset FCONV_GIT_COMMIT
                                    fi

                                    experiment_number=$((
                                        (RUN_NUMBER - 1) * ${#FCONV_MODES[@]}
                                        + mode_index + 1
                                    ))
                                    mode_label="${run_label} | FCONV_ENABLE-${FCONV_ENABLE} | VAE_DTYPE-${VAE_DTYPE}"
                                    echo "[${experiment_number}/${TOTAL_RUNS}] [NPU ${ASCEND_RT_VISIBLE_DEVICES}] ${mode_label}"
                                    "${command[@]}" --experiments-dir "$experiments_dir"
                                    return_code=$?
                                    case "${return_code}" in
                                        0)
                                            COMPLETED_RUNS=$((COMPLETED_RUNS + 1))
                                            echo "Completed: ${mode_label}"
                                            ;;
                                        3)
                                            SKIPPED_RUNS=$((SKIPPED_RUNS + 1))
                                            echo "Skipped: ${mode_label}"
                                            ;;
                                        *)
                                            echo "FAILED: ${mode_label}" >&2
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
done

printf '%s %s %s\n' "${COMPLETED_RUNS}" "${SKIPPED_RUNS}" "${FAILED_RUNS}" > "${WORKER_RESULTS}/${worker_index}"
}

WORKER_RESULTS="$(mktemp -d)" || exit 2
trap 'rm -rf -- "${WORKER_RESULTS}"' EXIT
worker_pids=()
for worker_index in "${!NPU_DEVICES[@]}"; do
    run_worker "${worker_index}" &
    worker_pids+=("$!")
done
worker_failed=0
for pid in "${worker_pids[@]}"; do
    wait "${pid}" || worker_failed=1
done
for worker_index in "${!NPU_DEVICES[@]}"; do
    if read -r completed skipped failed < "${WORKER_RESULTS}/${worker_index}"; then
        COMPLETED_RUNS=$((COMPLETED_RUNS + completed))
        SKIPPED_RUNS=$((SKIPPED_RUNS + skipped))
        FAILED_RUNS=$((FAILED_RUNS + failed))
    else
        worker_failed=1
    fi
done

if (( worker_failed )); then
    echo "Inference failed: an NPU worker exited unexpectedly." >&2
    exit 1
fi
if (( FAILED_RUNS > 0 )); then
    echo "Inference finished: ${COMPLETED_RUNS} completed, ${SKIPPED_RUNS} skipped, ${FAILED_RUNS} failed (${TOTAL_RUNS} total)." >&2
    exit 1
fi

echo "Inference completed successfully: ${COMPLETED_RUNS} completed, ${SKIPPED_RUNS} skipped (${TOTAL_RUNS} total)."
