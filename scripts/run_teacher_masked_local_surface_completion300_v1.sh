#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/genvggt360
OUT="$ROOT/outputs/uco3d_teacher_masked_local_surface_completion300_v1"
mkdir -p "$OUT"

exec "$ROOT/env/bin/python" "$ROOT/src/train_teacher_masked_local_surface_completion.py" \
  --config "$ROOT/configs/teacher_masked_local_surface_completion300_v1.json" \
  --warm-start "$ROOT/outputs/uco3d_teacher_local_surface_autoencoder300_v2_1/best.pt" \
  --selection-run-dir "$ROOT/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT"
