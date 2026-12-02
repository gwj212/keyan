#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/genvggt360
OUT="$ROOT/outputs/uco3d_teacher_surface_token_balance7700_n2_4_v1"
FREE_GIB=$(df -BG /root | awk 'NR==2 {gsub(/G/, "", $4); print $4}')
if (( FREE_GIB < 300 )); then
  echo "[safety-stop] free_disk=${FREE_GIB}GiB threshold=300GiB" >&2
  exit 70
fi
mkdir -p "$OUT"
echo $$ > "$OUT/train.pid"
exec "$ROOT/env/bin/python" "$ROOT/src/evaluate_surface_token_safety_n2.py" \
  --config "$ROOT/configs/teacher_surface_token_balance7700_n2_4_v1.json" \
  --pointr-root "$ROOT/third_party/PoinTr" \
  --adapointr-checkpoint "$ROOT/outputs/uco3d_adapointr_teacher_center300_v1/best.pt" \
  --flow-checkpoint "$ROOT/outputs/uco3d_teacher_surface_token_flow7700_n1_v2/best.pt" \
  --local-decoder-checkpoint "$ROOT/outputs/uco3d_teacher_masked_local_surface_completion300_v1/best.pt" \
  --selection-run-dir "$ROOT/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT" --full-train-protocol --train-quality-ranker --balance-audit "$@"
