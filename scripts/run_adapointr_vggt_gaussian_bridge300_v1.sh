#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/genvggt360
OUT="$ROOT/outputs/uco3d_adapointr_vggt_gaussian_bridge300_v1"
FREE=$(df -BG /root | awk 'NR==2 {gsub("G", "", $4); print $4}')
if [[ "$FREE" -lt 300 ]]; then
  echo "[abort] only ${FREE}GiB free" >&2
  exit 2
fi
mkdir -p "$OUT"
echo $$ > "$OUT/train.pid"
exec "$ROOT/env/bin/python" "$ROOT/src/train_adapointr_vggt_gaussian_bridge.py" \
  --config "$ROOT/configs/adapointr_vggt_gaussian_bridge300_v1.json" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --adapointr-checkpoint "$ROOT/outputs/uco3d_adapointr_teacher_center300_v1/best.pt" \
  --pointr-root "$ROOT/third_party/PoinTr" \
  --oracle-warm-start "$ROOT/outputs/uco3d_teacher_masked_local_surface_completion300_v1/best.pt" \
  --selection-run-dir "$ROOT/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT"
