#!/usr/bin/env bash
set -euo pipefail
# Resolve a caller-supplied CSV directory before switching to the repository root.
if [[ -n "${SWEEP_INPUT_DIR:-}" && "$SWEEP_INPUT_DIR" != /* ]]; then
    SWEEP_INPUT_DIR="$PWD/$SWEEP_INPUT_DIR"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

sweep_args=()
dry_run=0
for option in "$@"; do
    case "$option" in
        --profile-ops-nn|--rerun-existing)
            sweep_args+=("$option")
            ;;
        --dry-run)
            dry_run=1
            sweep_args+=("$option")
            ;;
        -h|--help)
            echo 'Usage: bash artifact/hpdc2027/run_standalone.sh [--profile-ops-nn] [--rerun-existing] [--dry-run]'
            echo 'Set SWEEP_INPUT_DIR to choose a directory containing shapes_FP32.csv and shapes_BF16.csv.'
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$option" >&2
            exit 2
            ;;
    esac
done

commit=$(python3 artifact/hpdc2027/paths.py)
export COMMIT_LABEL="$commit"
results="artifact/hpdc2027/results_${commit}_inference"
inputs="${SWEEP_INPUT_DIR:-$results}"
sweep_dir="artifact/hpdc2027/results_${commit}_standalone"
for dtype in FP32 BF16; do
    input="$inputs/shapes_$dtype.csv"
    if [[ ! -s "$input" ]]; then
        printf 'Missing shape CSV %s. Run bash artifact/hpdc2027/analyse_inference.sh first.\n' "$input" >&2
        exit 1
    fi
done

python3 -u benchmark/run_conv3d_sweep.py \
    "$inputs/shapes_FP32.csv" "$inputs/shapes_BF16.csv" "${sweep_args[@]}"

if (( dry_run )); then
    exit 0
fi

for dtype in FP32 BF16; do
    python3 -u analysis/analyse_conv3d_sweep.py "$sweep_dir/shapes_$dtype.csv" \
        --output "$sweep_dir/convolution_sweep_analysis_$dtype.png" \
        --report "$sweep_dir/convolution_sweep_report_$dtype.txt"
done
