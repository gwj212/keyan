#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH=/root/genvggt360/env/lib/python3.10/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}
cd /root/genvggt360
OUT=/root/genvggt360/outputs/full_gaussian_completion_overfit40_v1
mkdir -p "$OUT"
exec env/bin/python src/train_full_gaussian_completion_v1.py \
  --case-config configs/vggt_surface_token_flow_bridge300_v4.json \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --adapointr-checkpoint outputs/uco3d_adapointr_teacher_center300_imageonly_canonical_v2/best.pt \
  --pointr-root third_party/PoinTr \
  --selection-run-dir outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1 \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT" --train-scenes 40 --steps 4000 --query-count 512 \
  --visible-count 512 --hidden-count 2048 --render-long-side 128 \
  --learning-rate 8e-5 --checkpoint-every 250
