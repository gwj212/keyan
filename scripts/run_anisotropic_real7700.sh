#!/usr/bin/env bash
set -euo pipefail

cd /root/genvggt360

exec ./env/bin/python src/train_anisotropic_real_k.py \
  --config /root/genvggt360/configs/anisotropic_real7700.json \
  --initial-head /root/genvggt360/outputs/p2_anisotropic_real300_v1/completion_head.pt \
  --output /root/genvggt360/outputs/p3_anisotropic_real7700_v2
