#!/usr/bin/env bash
set -euo pipefail
# Resolve a caller-supplied CSV directory before switching to the repository root.
if [[ -n "${SWEEP_INPUT_DIR:-}" && "$SWEEP_INPUT_DIR" != /* ]]; then
    SWEEP_INPUT_DIR="$PWD/$SWEEP_INPUT_DIR"
fi
artifact_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
cd -- "$artifact_dir/../.."

sweep_args=()
for option in "$@"; do
    case "$option" in
        --profile-ops-nn|--rerun-existing|--dry-run)
            sweep_args+=("$option")
            ;;
        -h|--help)
            echo "Usage: bash $0 [--profile-ops-nn] [--rerun-existing] [--dry-run]"
            echo 'Uses local inference results or the bundled GT reference if the directory is missing.'
            echo 'Set SWEEP_INPUT_DIR to choose a directory containing shapes_FP32.csv and shapes_BF16.csv.'
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$option" >&2
            exit 2
            ;;
    esac
done

commit=$(python3 "$artifact_dir/paths.py")
if [[ -n "${SWEEP_INPUT_DIR:-}" ]]; then
    inputs="$SWEEP_INPUT_DIR"
else
    inputs=$(python3 "$artifact_dir/paths.py" --inference-inputs "$artifact_dir/results_${commit}_inference") || {
        echo "Run analyse_inference.sh or set SWEEP_INPUT_DIR to the directory containing both shape CSVs." >&2
        exit 1
    }
fi
for dtype in FP32 BF16; do
    input="$inputs/shapes_$dtype.csv"
    if [[ ! -f "$input" || ! -s "$input" ]]; then
        printf 'Missing or empty shape CSV: %s. Check SWEEP_INPUT_DIR or run analyse_inference.sh.\n' "$input" >&2
        exit 1
    fi
done

python3 -u benchmark/run_conv3d_sweep.py \
    --commit-label "$commit" \
    --experiments-dir "$artifact_dir/experiments_${commit}_standalone" \
    --output-dir "$artifact_dir/results_${commit}_standalone" \
    "$inputs/shapes_FP32.csv" "$inputs/shapes_BF16.csv" "${sweep_args[@]}"
