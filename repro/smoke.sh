#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
output=$(realpath -m -- "${1:-$root/outputs/local_check}")
data=${DATASET_ROOT:-/root/datasets}
export HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="$root/env/lib/python3.10/site-packages/nvidia/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$root"
env/bin/python -u src/train_full_gaussian_completion_v2.py \
    --case-config configs/vggt_surface_token_flow_bridge300_v4.json \
    --stage2a "${STAGE2A_CHECKPOINT:-$root/outputs/stage2a_full_v4/best.pt}" \
    --adapointr-checkpoint "${ADAPOINTR_TEACHER_CHECKPOINT:-$root/outputs/uco3d_adapointr_teacher_center300_imageonly_canonical_v2/best.pt}" \
    --pointr-root third_party/PoinTr --selection-run-dir repro \
    --uco3d-root "$data/uco3d/full" --uco3d-protocol-dir "$data/uco3d/vggt360_v1" \
    --output "$output" --train-scenes 1 --steps 1 --query-count 128 \
    --visible-count 384 --hidden-count 768 --render-long-side 96 --storage-long-side 128 \
    --checkpoint-every 0 --smoke
test -s "$output/summary.json" && test -s "$output/last.pt"
