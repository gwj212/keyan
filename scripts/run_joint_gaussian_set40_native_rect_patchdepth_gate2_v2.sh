#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output="$project/outputs/uco3d_joint_gaussian_set40_native_rect_patchdepth_gate2_v2"
mkdir -p "$output"

exec "$project/env/bin/python" \
  "$project/src/train_joint_gaussian_set_rectangular.py" \
  --config "$project/configs/joint_gaussian_set40_native_rect_patchdepth_gate2_v2.json" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field "$project/outputs/uco3d_joint_gaussian_set40_native_rect_gate1_v1/last.pt" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output" \
  "$@"
