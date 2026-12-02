#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output=${OUTPUT_ROOT:-$project/outputs/uco3d_native_rect_h518_w924_completion_v18}
mkdir -p "$output/shard0" "$output/shard1"
echo $$ > "$output/run_all.pid"
echo running > "$output/status.txt"

finish() {
  code=$?
  if [[ $code -eq 0 ]]; then
    echo complete > "$output/status.txt"
  else
    echo "failed exit_code=$code" > "$output/status.txt"
  fi
  exit "$code"
}
trap finish EXIT

for shard in 0 1; do
  available_gib=$(df -BG --output=avail /root | tail -1 | tr -dc '0-9')
  if [[ -z "$available_gib" || "$available_gib" -lt 300 ]]; then
    echo "disk_guard available_gib=${available_gib:-unknown}" > "$output/status.txt"
    exit 90
  fi
  echo "running shard$shard" > "$output/status.txt"
  SHARD_INDEX="$shard" OUTPUT_ROOT="$output" \
    bash "$project/scripts/run_uco3d_rectangular_completion_v16.sh" \
    > "$output/shard$shard/run.log" 2>&1
done

echo aggregating > "$output/status.txt"
OUTPUT_ROOT="$output" \
  bash "$project/scripts/aggregate_uco3d_rectangular_completion_v16.sh" \
  > "$output/aggregate.log" 2>&1
