#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
source_model="$project/outputs/uco3d_unified_teacher_gaussian40_vggt518_v1"
output="$project/outputs/uco3d_unified_alltargets_objectmasked_v1"
mkdir -p "$output"

exec "$project/env/bin/python" \
  "$project/src/evaluate_unified_all_target_object_masked.py" \
  --model-output "$source_model" \
  --eval-output "$output" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field "$project/outputs/uco3d_joint_gaussian_set40_native_rect_patchdepth_gate2_v2/last.pt" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --max-scenes 10 \
  --condition-counts 1 2 4 8 \
  --save-comparisons
