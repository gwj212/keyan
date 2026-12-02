#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output=${OUTPUT_ROOT:-$project/outputs/uco3d_native_rect_h518_w924_completion_v18}
shard=${SHARD_INDEX:?set SHARD_INDEX to 0 or 1}
read -r -a condition_counts <<< "${CONDITION_COUNTS:-1 4 8}"
limit_args=()
if [[ -n "${LIMIT_SCENES:-}" ]]; then
  limit_args+=(--limit-scenes "$LIMIT_SCENES")
fi
if [[ -n "${SCENE:-}" ]]; then
  limit_args+=(--scene "$SCENE")
fi

mkdir -p "$output/shard$shard"
exec "$project/env/bin/python" -u \
  "$project/src/evaluate_uco3d_rectangular_completion.py" \
  --config "$project/configs/visibility_complement_generative_sparsebudget40_uco3d_directionalteacher_v15.json" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --field "$project/outputs/uco3d_generative_sparsebudget40_uco3d_directionalteacher_v15/visibility_complement_field.pt" \
  --uco3d-root /root/datasets/uco3d/full \
  --protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$output/shard$shard" \
  --shard-index "$shard" \
  --num-shards 2 \
  --condition-counts "${condition_counts[@]}" \
  --target-views 4 \
  "${limit_args[@]}"
