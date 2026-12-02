#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output="$project/outputs/uco3d_unified_surface_ownership7700_vggt518_v2"
mkdir -p "$output"

available_gib=$(df -BG /root | awk 'NR==2 {gsub("G", "", $4); print $4}')
if [[ "$available_gib" -lt 300 ]]; then
  echo "[abort] free disk ${available_gib}GiB is below 300GiB" >&2
  exit 2
fi

exec "$project/env/bin/python" \
  "$project/src/train_unified_teacher_gaussian.py" \
  --config "$project/configs/unified_surface_ownership7700_vggt518_v2.json" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field "$project/outputs/uco3d_joint_gaussian_set40_native_rect_patchdepth_gate2_v2/last.pt" \
  --initial-decoder "$project/outputs/uco3d_unified_teacher_gaussian40_vggt518_v1/last.pt" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output" \
  "$@"
