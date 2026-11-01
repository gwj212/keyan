#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GPUS="${GPUS:-0,1,2,3}"
NPROC="${NPROC:-$(awk -F, '{print NF}' <<<"${GPUS}")}"

TRAIN_BACKEND="${TRAIN_BACKEND:-folder}"
if [[ "${TRAIN_BACKEND}" == "folder" ]]; then
  : "${TRAIN_DIR:?set TRAIN_DIR to the training scene root}"
elif [[ "${TRAIN_BACKEND}" == "webdataset" ]]; then
  if [[ -z "${TRAIN_SHARDS:-}" && -z "${TRAIN_WDS_CONFIG:-}" ]]; then
    echo "set TRAIN_SHARDS or TRAIN_WDS_CONFIG for WebDataset training" >&2
    exit 2
  fi
else
  echo "TRAIN_BACKEND must be folder or webdataset" >&2
  exit 2
fi
: "${TEST_DIR:?set TEST_DIR to the test scene root}"
: "${VGGT_MODEL:?set VGGT_MODEL to the local VGGT-1B directory}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a writable output directory}"

cd "${REPO_ROOT}"
CUDA_VISIBLE_DEVICES="${GPUS}" \
torchrun --standalone --nproc_per_node="${NPROC}" "${REPO_ROOT}/train_nogt.py"
