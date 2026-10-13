#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-wan-omni20}"
IMAGE="${IMAGE:-quay.io/ascend/vllm-omni:v0.20.0-a3}"
DEVICE_COUNT="${DEVICE_COUNT:-16}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
OMNI_HOST_DIR="${OMNI_HOST_DIR:-${REPO_ROOT}}"

if ! [[ "${DEVICE_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "DEVICE_COUNT must be a positive integer, got: ${DEVICE_COUNT}" >&2
  exit 2
fi
if [[ ! -d "${OMNI_HOST_DIR}" ]]; then
  echo "OMNI_HOST_DIR does not exist: ${OMNI_HOST_DIR}" >&2
  exit 2
fi

command=(
  docker run -itd
  --network=host
  --pid=host
  --ipc=host
  --privileged
  --name="${CONTAINER_NAME}"
  --device=/dev/davinci_manager
  --device=/dev/hisi_hdc
  --device=/dev/devmm_svm
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver
  -v /usr/local/dcmi:/usr/local/dcmi
  -v /usr/local/sbin:/usr/local/sbin
  -v /etc/ascend_install.info:/etc/ascend_install.info
  -v /etc/hccn.conf:/etc/hccn.conf
  -v /data/weights:/data/weights
  -v "${OMNI_HOST_DIR}:/workspace/omni"
  --hostname container
)
for ((device = 0; device < DEVICE_COUNT; device++)); do
  command+=(--device="/dev/davinci${device}")
done
command+=("${IMAGE}" bash)

"${command[@]}"
