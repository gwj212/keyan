#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output="$project/outputs/uco3d_generative_sparsebudget300_uco3d_teacherlatent_v12"
mkdir -p "$output"

resume_args=()
if [[ -f "$output/last.pt" ]]; then
  resume_args=(--resume-checkpoint "$output/last.pt")
fi

exec "$project/env/bin/python" \
  "$project/src/train_visibility_complement_field.py" \
  --config "$project/configs/visibility_complement_generative_sparsebudget300_uco3d_teacherlatent_v12.json" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field "$project/outputs/uco3d_generative_sparsebudget40_uco3d_teacherlatent_v11/visibility_complement_field.pt" \
  "${resume_args[@]}" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output"
