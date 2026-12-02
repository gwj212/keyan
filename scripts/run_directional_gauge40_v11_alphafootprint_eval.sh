#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output="$project/outputs/uco3d_directional_gauge40_v11_alphafootprint_eval"
mkdir -p "$output"

exec "$project/env/bin/python" \
  "$project/src/train_visibility_complement_field.py" \
  --config "$project/configs/visibility_complement_directional_gauge40_v11_alphafootprint_eval.json" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field "$project/outputs/uco3d_directional_gauge40_v7_eval200/visibility_complement_field.pt" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output"
