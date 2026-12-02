#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/genvggt360
OUT="$ROOT/outputs/uco3d_adapointr_completion_ownership300_v1"
mkdir -p "$OUT"

exec "$ROOT/env/bin/python" "$ROOT/src/train_adapointr_completion_ownership.py" \
  --pointr-root "$ROOT/third_party/PoinTr" \
  --checkpoint "$ROOT/outputs/uco3d_adapointr_teacher_center300_v1/best.pt" \
  --selection-run-dir "$ROOT/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT" \
  --epochs 20 \
  --train-candidates-per-row 2048
