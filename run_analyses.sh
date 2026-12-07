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

nohup python3 -u analysis/analyse_traces.py >"$logs/traces.log" 2>&1 </dev/null &
nohup python3 -u analysis/analyse_trace_histograms.py >"$logs/histograms.log" 2>&1 </dev/null &
nohup python3 -u analysis/analyse_end2end.py >"$logs/end2end.log" 2>&1 </dev/null &
nohup python3 -u analysis/compare_video_quality.py >"$logs/video_quality.log" 2>&1 </dev/null &
nohup python3 -u analysis/analyse_sweep.py "$results/fconv_sweep/shapes_BF16.csv" >"$logs/sweep.log" 2>&1 </dev/null &

echo "Analysis jobs started. Logs: $logs"
