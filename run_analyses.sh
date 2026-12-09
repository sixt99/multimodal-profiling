#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [[ ! -d experiments_conv3d_ops_nn ]]; then
    echo "Missing ops-nn baseline directory: experiments_conv3d_ops_nn" >&2
    exit 1
fi

commit=$(python3 artifact_paths.py)
results="results_$commit"
logs="$results/analysis-logs"
mkdir -p "$logs"

nohup python3 -u analysis/analyse_traces.py --histograms >"$logs/traces.log" 2>&1 </dev/null &
printf "Traces and histograms PID %s\n" "$!"
nohup python3 -u analysis/analyse_end2end.py >"$logs/end2end.log" 2>&1 </dev/null &
printf "End-to-end PID %s\n" "$!"
nohup python3 -u analysis/compare_video_quality.py >"$logs/video_quality.log" 2>&1 </dev/null &
printf "Video quality PID %s\n" "$!"
nohup python3 -u analysis/analyse_sweep.py "$results/fconv_sweep/shapes_BF16.csv" >"$logs/sweep.log" 2>&1 </dev/null &
printf "Sweep PID %s\n" "$!"

echo "Analysis jobs started. Logs: $logs"
