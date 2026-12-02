#!/usr/bin/env bash
set -euo pipefail

if pgrep -f "train_anisotropic_real_k.py.*anisotropic_real7700.json" >/dev/null; then
  echo "7700-scene training is already running" >&2
  exit 1
fi

cd /root/genvggt360

exec ./env/bin/python src/train_anisotropic_real_k.py \
  --config /root/genvggt360/configs/anisotropic_real7700.json \
  --initial-head /root/genvggt360/outputs/p2_anisotropic_real300_v1/completion_head.pt \
  --resume /root/genvggt360/outputs/p3_anisotropic_real7700_v2/last.pt \
  --output /root/genvggt360/outputs/p3_anisotropic_real7700_v2
