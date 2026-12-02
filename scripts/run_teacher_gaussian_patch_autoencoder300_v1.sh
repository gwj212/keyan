#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/genvggt360
OUTPUT="$ROOT/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1"
AVAILABLE_GIB=$(df -BG /root | awk 'NR==2 {gsub("G", "", $4); print $4}')
if [[ "$AVAILABLE_GIB" -lt 300 ]]; then
  echo "[abort] free disk ${AVAILABLE_GIB}GiB is below 300GiB" >&2
  exit 2
fi
mkdir -p "$OUTPUT"
echo $$ > "$OUTPUT/train.pid"
echo "[launch] output=$OUTPUT"
echo "[launch] config=$ROOT/configs/teacher_gaussian_patch_autoencoder300_v1.json"
exec "$ROOT/env/bin/python" \
  "$ROOT/src/train_teacher_gaussian_patch_autoencoder.py" \
  --config "$ROOT/configs/teacher_gaussian_patch_autoencoder300_v1.json" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUTPUT"
