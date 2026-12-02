#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/genvggt360
PYTHON="$ROOT/env/bin/python"
CONFIG="$ROOT/configs/teacher_visibility_completion40_fullscene_v1.json"
OUTPUT="$ROOT/outputs/uco3d_teacher_visibility_completion40_fullscene_v1"

mkdir -p "$OUTPUT"
echo $$ > "$OUTPUT/train.pid"
exec "$PYTHON" "$ROOT/src/train_teacher_visibility_completion.py" \
  --config "$CONFIG" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUTPUT"
