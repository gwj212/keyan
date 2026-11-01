#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROFILE="smoke"
ENV_FILE="${CLUSTER_ENV_FILE:-}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash scripts/run_cluster.sh --profile smoke|small|medium|full [--env-file PATH] [--dry-run]

Run the same command once per node. NODE_RANK must be different on each node;
all other rendezvous settings must match. Slurm variables are used when present.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:?missing profile}"; shift 2 ;;
    --env-file) ENV_FILE="${2:?missing env file}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${PROFILE}" in
  smoke|small|medium|full) ;;
  *) echo "profile must be smoke, small, medium, or full" >&2; exit 2 ;;
esac

if [[ -n "${ENV_FILE}" ]]; then
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "cluster env file not found: ${ENV_FILE}" >&2
    exit 2
  fi
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

NNODES="${NNODES:-${SLURM_NNODES:-1}}"
NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
: "${GPUS_PER_NODE:?set GPUS_PER_NODE to the number of GPUs used on each node}"
: "${TEST_DIR:?set TEST_DIR to the shared test scene root}"
: "${VGGT_MODEL:?set VGGT_MODEL to the shared VGGT-1B directory}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a shared writable output directory}"

TRAIN_BACKEND="${TRAIN_BACKEND:-webdataset}"
if [[ "${TRAIN_BACKEND}" == "folder" ]]; then
  : "${TRAIN_DIR:?set TRAIN_DIR for folder training}"
elif [[ "${TRAIN_BACKEND}" == "webdataset" ]]; then
  if [[ -z "${TRAIN_SHARDS:-}" && -z "${TRAIN_WDS_CONFIG:-}" ]]; then
    echo "set TRAIN_SHARDS or TRAIN_WDS_CONFIG for WebDataset training" >&2
    exit 2
  fi
else
  echo "TRAIN_BACKEND must be folder or webdataset" >&2
  exit 2
fi

export TRAIN_BACKEND MASTER_ADDR MASTER_PORT NNODES NODE_RANK GPUS_PER_NODE
export STEP_BUDGET_MODE="${STEP_BUDGET_MODE:-updates}"
export TRAIN_VIEWS_PER_STEP="${TRAIN_VIEWS_PER_STEP:-5}"

if [[ "${PROFILE}" == "smoke" ]]; then
  export OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-${OUTPUT_DIR}_smoke}"
  export LOW_VRAM_MODE="${SMOKE_LOW_VRAM_MODE:-1}"
  export FREEZE_DPT_FEATURE_HEAD="${SMOKE_FREEZE_DPT_FEATURE_HEAD:-1}"
  export SKIP_TEST_PRECOMPUTE="1"
  export MAX_IMG_SIDE="${SMOKE_MAX_IMG_SIDE:-56}"
  export HARD_STOP_STEP="${SMOKE_HARD_STOP_STEP:-2}"
  export NUM_EPOCHS="1"
  export LOG_INTERVAL="1"
  export EVAL_INTERVAL="999999"
  export SAVE_INTERVAL="999999"
  export WDS_NUM_WORKERS="${SMOKE_WDS_NUM_WORKERS:-0}"
  export WDS_SHUFFLE_BUFFER="0"
fi

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"
echo "profile=${PROFILE} nnodes=${NNODES} node_rank=${NODE_RANK} gpus_per_node=${GPUS_PER_NODE} backend=${TRAIN_BACKEND}"

COMMAND=(
  torchrun
  --nnodes="${NNODES}"
  --nproc_per_node="${GPUS_PER_NODE}"
  --node_rank="${NODE_RANK}"
  --master_addr="${MASTER_ADDR}"
  --master_port="${MASTER_PORT}"
  "${REPO_ROOT}/train_nogt.py"
)
if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'dry-run command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi
exec "${COMMAND[@]}"
