#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: $0 COMMAND [ARG ...]" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export FCONV_ENABLE="${FCONV_ENABLE:-1}"
export FCONV_REPORT_AT_EXIT="${FCONV_REPORT_AT_EXIT:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

BOOLEAN_VARIABLES=(
    FCONV_ENABLE
    FCONV_REPORT_AT_EXIT
    FCONV_LOG_SHAPES
    FCONV_STRICT_SHAPES
)
for variable in "${BOOLEAN_VARIABLES[@]}"; do
    if [[ -v "${variable}" ]]; then
        value="${!variable}"
        if [[ "${value}" != 0 && "${value}" != 1 ]]; then
            echo "${variable} must be 0 or 1, got: ${value}" >&2
            exit 2
        fi
    fi
done

exec "$@"
