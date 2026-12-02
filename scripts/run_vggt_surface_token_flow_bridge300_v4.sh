#!/usr/bin/env bash
set -euo pipefail

OUT=/root/genvggt360/outputs/uco3d_vggt_surface_token_flow_bridge300_v4
mkdir -p "$OUT"
cd /root/genvggt360

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

exec /root/genvggt360/env/bin/python \
  /root/genvggt360/src/train_vggt_surface_token_flow_bridge.py \
  --config /root/genvggt360/configs/vggt_surface_token_flow_bridge300_v4.json \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --adapointr-checkpoint /root/genvggt360/outputs/uco3d_adapointr_teacher_center300_imageonly_canonical_v2/best.pt \
  --pointr-root /root/genvggt360/third_party/PoinTr \
  --flow-initialize /root/genvggt360/outputs/uco3d_teacher_surface_token_flow300_n1_v1/best.pt \
  --decoder-initialize /root/genvggt360/outputs/uco3d_adapointr_vggt_gaussian_bridge300_imageonly_v3/best.pt \
  --selection-run-dir /root/genvggt360/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1 \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT" "$@"
