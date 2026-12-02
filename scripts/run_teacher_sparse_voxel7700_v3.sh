#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output="$project/outputs/uco3d_teacher_sparse_voxel7700_v3"
mkdir -p "$output"
available_gib=$(df -BG /root | awk 'NR==2 {gsub("G", "", $4); print $4}')
if [[ "$available_gib" -lt 300 ]]; then
  echo "[abort] free disk ${available_gib}GiB is below 300GiB" >&2
  exit 2
fi
exec "$project/env/bin/python" \
  "$project/src/train_teacher_sparse_voxel_autoencoder.py" \
  --config "$project/configs/teacher_sparse_voxel7700_v3.json" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output" \
  "$@"
