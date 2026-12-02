#!/usr/bin/env bash
set -euo pipefail

output=/root/genvggt360/outputs/uco3d_adaptive_splitclone300_v1
mkdir -p "$output"
echo "$$" > "$output/train.pid"

exec /root/miniconda3/bin/conda run --no-capture-output \
  -p /root/genvggt360/env \
  python /root/genvggt360/src/train_visibility_complement_field.py \
  --config /root/genvggt360/configs/visibility_complement_adaptive_splitclone300_v1.json \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field /root/genvggt360/outputs/uco3d_visibility7700_validcanvas_objopacity050_v1/visibility_complement_field.pt \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output"
