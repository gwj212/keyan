#!/usr/bin/env bash
set -euo pipefail

PROJECT=/root/genvggt360
V14=$PROJECT/outputs/uco3d_vggt_complete_gs300_joint_camera_v14
VIS=$V14/visualizations_stratified_v1
SMOKE=$PROJECT/outputs/uco3d_vggt_complete_gs300_preserve_dense_v14_1_smoke_k8
FORMAL=$PROJECT/outputs/uco3d_vggt_complete_gs300_preserve_dense_v14_1

echo "[wait-gpu] $(date -Is) waiting for CUDA"
while ! $PROJECT/env/bin/python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 1)' >/dev/null 2>&1; do
  sleep 60
done
echo "[gpu-ready] $(date -Is)"

available_kib=$(df --output=avail /root | tail -n 1)
if (( available_kib < 300 * 1024 * 1024 )); then
  echo "[disk-stop] available_kib=$available_kib"
  exit 70
fi

rm -rf "$VIS"
mkdir -p "$VIS"
echo "[visual-start] $(date -Is)"
CUDA_VISIBLE_DEVICES=0 $PROJECT/env/bin/python \
  $PROJECT/src/visualize_unified_v12_stratified.py \
  --experiment "$V14" \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field $PROJECT/checkpoints/uco3d_generative_sparsebudget7700_frozen_field_v4.pt \
  --uco3d-root /root/datasets/uco3d/full \
  --protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$VIS" 2>&1 | tee "$VIS/run.log"
echo "[visual-complete] $(date -Is)"

rm -rf "$SMOKE"
mkdir -p "$SMOKE"
echo "[smoke-start] $(date -Is)"
CUDA_VISIBLE_DEVICES=0 $PROJECT/env/bin/python \
  $PROJECT/src/train_unified_teacher_gaussian.py \
  --config $PROJECT/configs/vggt_complete_gs300_preserve_dense_v14_1.json \
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt \
  --initial-field $PROJECT/checkpoints/uco3d_generative_sparsebudget7700_frozen_field_v4.pt \
  --uco3d-root /root/datasets/uco3d/full \
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1 \
  --output "$SMOKE" \
  --maximum-steps 2 --force-k 8 --skip-validation --no-checkpoint \
  2>&1 | tee "$SMOKE/run.log"
grep -q '^\[diagnostic-complete\]' "$SMOKE/run.log"
if grep -Eqi 'nan|oom|out of memory|traceback|non-finite' "$SMOKE/run.log"; then
  echo "[smoke-stop] numerical or memory failure"
  exit 71
fi
echo "[smoke-complete] $(date -Is)"

echo "[formal-start] $(date -Is)"
$PROJECT/scripts/start_vggt_complete_gs300_preserve_dense_v14_1.sh
