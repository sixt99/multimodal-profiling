#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$source_dir/../.." && pwd)
cmake -S "$source_dir" -B "$repo_root/build/convolution" -DCMAKE_BUILD_TYPE=Release
cmake --build "$repo_root/build/convolution" --parallel
printf '\nBenchmark executable: %s\n' "$repo_root/build/convolution/convolution_benchmark"
