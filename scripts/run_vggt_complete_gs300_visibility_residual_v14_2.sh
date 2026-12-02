#!/usr/bin/env bash
set -euo pipefail

PROJECT=/root/genvggt360
OUTPUT=$PROJECT/outputs/uco3d_vggt_complete_gs300_visibility_residual_v14_2
mkdir -p "$OUTPUT"

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec $PROJECT/env/bin/python \
  $PROJECT/src/train_unified_teacher_gaussian.py \
  --config $PROJECT/configs/vggt_complete_gs300_visibility_residual_v14_2.json \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field $PROJECT/checkpoints/uco3d_generative_sparsebudget7700_frozen_field_v4.pt \
  --initial-decoder $PROJECT/outputs/uco3d_vggt_complete_gs300_preserve_dense_v14_1/last.pt \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUTPUT"
