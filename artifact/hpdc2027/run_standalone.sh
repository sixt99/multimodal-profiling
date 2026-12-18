#!/usr/bin/env bash
set -euo pipefail
# Resolve a caller-supplied CSV directory before switching to the repository root.
if [[ -n "${SWEEP_INPUT_DIR:-}" && "$SWEEP_INPUT_DIR" != /* ]]; then
    SWEEP_INPUT_DIR="$PWD/$SWEEP_INPUT_DIR"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

sweep_args=()
for option in "$@"; do
    case "$option" in
        --profile-ops-nn|--rerun-existing|--dry-run)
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

artifact_dir="$PWD/artifact/hpdc2027"
commit=$(python3 "$artifact_dir/paths.py")
inputs="${SWEEP_INPUT_DIR:-$artifact_dir/results_${commit}_inference}"
for dtype in FP32 BF16; do
    input="$inputs/shapes_$dtype.csv"
    if [[ ! -s "$input" ]]; then
        printf 'Missing shape CSV %s. Run bash artifact/hpdc2027/analyse_inference.sh first.\n' "$input" >&2
        exit 1
    fi
done

python3 -u benchmark/run_conv3d_sweep.py \
    --commit-label "$commit" \
    --experiments-dir "$artifact_dir/experiments_${commit}_standalone" \
    --output-dir "$artifact_dir/results_${commit}_standalone" \
    "$inputs/shapes_FP32.csv" "$inputs/shapes_BF16.csv" "${sweep_args[@]}"
