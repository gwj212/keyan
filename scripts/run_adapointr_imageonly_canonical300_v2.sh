#!/usr/bin/env bash
set -euo pipefail

OUT=/root/genvggt360/outputs/uco3d_adapointr_teacher_center300_imageonly_canonical_v2
mkdir -p "$OUT"
cd /root/genvggt360
nohup /root/genvggt360/env/bin/python \
  /root/genvggt360/src/train_adapointr_teacher_centers.py \
  --config /root/genvggt360/configs/adapointr_teacher_center300_imageonly_canonical_v2.json \
  --pointr-root /root/genvggt360/third_party/PoinTr \
  --checkpoint /root/genvggt360/third_party/PoinTr/pretrained/AdaPoinTr_ShapeNet55.pth \
  --selection-run-dir /root/genvggt360/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1 \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT" > "$OUT/run.log" 2>&1 &
pid=$!
echo "$pid" > "$OUT/train.pid"
echo "PID=$pid"
sleep 2
ps -p "$pid" -o pid,stat,etime,%cpu,%mem,cmd --no-headers
