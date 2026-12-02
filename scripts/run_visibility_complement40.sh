#!/usr/bin/env bash
set -euo pipefail

cd /root/genvggt360

exec ./env/bin/python src/train_visibility_complement_field.py \
  --config /root/genvggt360/configs/visibility_complement40.json \
  --initial-object-head /root/genvggt360/outputs/p3_anisotropic_real7700_v2/completion_head.pt \
  --output /root/genvggt360/outputs/p5_visibility_complement40_v1
