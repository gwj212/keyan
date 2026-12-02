#!/usr/bin/env bash
set -euo pipefail

project=/root/genvggt360
output=${OUTPUT_ROOT:-$project/outputs/uco3d_native_rect_h518_w924_completion_v18}
exec "$project/env/bin/python" -u \
  "$project/src/aggregate_uco3d_rectangular_completion.py" \
  --root "$output" --shards 2
