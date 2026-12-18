#!/usr/bin/env bash
set -euo pipefail
artifact_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
cd -- "$artifact_dir/../.."

commit=$(python3 "$artifact_dir/paths.py")
fconv="$artifact_dir/experiments_${commit}_inference"
baseline="$artifact_dir/experiments_conv3d_ops_nn_inference"
results="$artifact_dir/results_${commit}_inference"
for directory in "$fconv" "$baseline"; do
    if [[ ! -d "$directory" ]]; then
        echo "Missing inference directory: $directory" >&2
        exit 1
    fi
done
logs="$results/analysis-logs"
mkdir -p "$logs"

pids=()
job_logs=()

stop_analyses() {
    local exit_status="$1"
    local -a running
    mapfile -t running < <(jobs -pr)
    if (( ${#running[@]} )); then
        kill -TERM "${running[@]}" 2>/dev/null || true
        wait "${running[@]}" 2>/dev/null || true
    fi
    printf 'Analyses interrupted. Partial results may be present in %s\n' "$results" >&2
    exit "$exit_status"
}

trap 'stop_analyses 130' INT
trap 'stop_analyses 143' TERM

start_analysis() {
    local log="$logs/$1.log"
    shift
    python3 -u "$@" --experiments-dir "$fconv" --conv3d_ops_nn-experiments-dir "$baseline" \
        --output-dir "$results" >"$log" 2>&1 </dev/null &
    pids+=("$!")
    job_logs+=("$log")
    printf 'Started PID %s, logging to %s\n' "$!" "$log"
}

start_analysis traces analysis/analyse_traces.py --histograms
start_analysis end2end analysis/analyse_end2end.py
start_analysis video_quality analysis/compare_video_quality.py

status=0
for index in "${!pids[@]}"; do
    if ! wait "${pids[index]}"; then
        printf 'Analysis failed. See %s\n' "${job_logs[index]}" >&2
        status=1
    fi
done
if (( status == 0 )); then
    printf 'Analyses complete. Results in %s\n' "$results"
fi
exit "$status"
