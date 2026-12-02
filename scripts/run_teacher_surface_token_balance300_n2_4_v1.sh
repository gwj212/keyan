#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/genvggt360
OUT="$ROOT/outputs/uco3d_teacher_surface_token_balance300_n2_4_v1"
mkdir -p "$OUT"
echo $$ > "$OUT/eval.pid"
exec "$ROOT/env/bin/python" "$ROOT/src/evaluate_surface_token_safety_n2.py" \
  --config "$ROOT/configs/teacher_surface_token_balance300_n2_4_v1.json" \
  --pointr-root "$ROOT/third_party/PoinTr" \
  --adapointr-checkpoint "$ROOT/outputs/uco3d_adapointr_teacher_center300_v1/best.pt" \
  --flow-checkpoint "$ROOT/outputs/uco3d_teacher_surface_token_flow300_n1_v1/best.pt" \
  --local-decoder-checkpoint "$ROOT/outputs/uco3d_teacher_masked_local_surface_completion300_v1/best.pt" \
  --gate-checkpoint "$ROOT/outputs/uco3d_teacher_surface_token_safety300_n2_v1/cardinality_gate.pt" \
  --quality-ranker-checkpoint "$ROOT/outputs/uco3d_teacher_surface_token_quality_ranker300_n2_3_v1/candidate_quality_ranker.pt" \
  --selection-run-dir "$ROOT/outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1" \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$OUT" --balance-audit
