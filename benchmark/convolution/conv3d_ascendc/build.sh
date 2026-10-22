#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$source_dir/../../.." && pwd)
cmake -S "$source_dir" -B "$repo_root/build/conv3d_ascendc-current" -DCMAKE_BUILD_TYPE=Release
cmake --build "$repo_root/build/conv3d_ascendc-current" --parallel
printf '\nexport FCONV_CONV3D_ASCENDC_LIBRARY=%q\n' "$repo_root/build/conv3d_ascendc-current/libconv3d_ascendc.so"
