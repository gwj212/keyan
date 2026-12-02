#!/usr/bin/env bash
set -euo pipefail

cd /root/genvggt360
PY=/root/genvggt360/env/bin/python
STAGE2A=/root/genvggt360/outputs/stage2a_full_v4/best.pt
DATA=/root/datasets/uco3d/full
PROTOCOL=/root/datasets/uco3d/vggt360_v1
V12=outputs/uco3d_joint_image_completion7700_dynamic_v12/last.pt
COLD=outputs/uco3d_joint_image_completion300_teacher_residual_cold_v13
HOT=outputs/uco3d_joint_image_completion300_teacher_residual_hot_v13
COMPARE=outputs/uco3d_joint_image_completion300_teacher_residual_compare_v13

rm -rf "$COLD" "$HOT" "$COMPARE"
mkdir -p "$COLD" "$HOT" "$COMPARE"

echo "[orchestrator] cold start $(date -Is)"
CUDA_VISIBLE_DEVICES=0 "$PY" src/train_unified_teacher_gaussian.py \
  --config configs/joint_image_completion300_teacher_residual_cold_v13.json \
  --stage2a "$STAGE2A" \
  --uco3d-root "$DATA" \
  --uco3d-protocol-dir "$PROTOCOL" \
  --output "$COLD" > "$COLD/run.log" 2>&1
echo "[orchestrator] cold complete $(date -Is)"

echo "[orchestrator] hot start $(date -Is)"
CUDA_VISIBLE_DEVICES=0 "$PY" src/train_unified_teacher_gaussian.py \
  --config configs/joint_image_completion300_teacher_residual_hot_v13.json \
  --stage2a "$STAGE2A" \
  --initial-field "$V12" \
  --initial-decoder "$V12" \
  --uco3d-root "$DATA" \
  --uco3d-protocol-dir "$PROTOCOL" \
  --output "$HOT" > "$HOT/run.log" 2>&1
echo "[orchestrator] hot complete $(date -Is)"

echo "[orchestrator] comparison start $(date -Is)"
CUDA_VISIBLE_DEVICES=0 "$PY" src/visualize_v13_cold_hot_compare.py \
  --cold "$COLD" \
  --hot "$HOT" \
  --stage2a "$STAGE2A" \
  --uco3d-root "$DATA" \
  --protocol-dir "$PROTOCOL" \
  --output "$COMPARE" > "$COMPARE/generate.log" 2>&1
echo "[orchestrator] comparison complete $(date -Is)"

rm -rf \
  outputs/uco3d_joint_image_completion300_teacher_residual_cold_v13_smoke \
  outputs/uco3d_joint_image_completion300_teacher_residual_hot_v13_smoke
touch "$COMPARE/COMPLETE"
