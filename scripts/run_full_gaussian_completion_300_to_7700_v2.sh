#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH=/root/genvggt360/env/lib/python3.10/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}
cd /root/genvggt360

ROOT=/root/genvggt360/outputs/full_gaussian_completion_v2
SMOKE="$ROOT/smoke2"
GATE="$ROOT/gate300"
FULL="$ROOT/full7700"
mkdir -p "$SMOKE" "$GATE" "$FULL"

COMMON=(
  --case-config configs/vggt_surface_token_flow_bridge300_v4.json
  --stage2a /root/genvggt360/outputs/stage2a_full_v4/best.pt
  --adapointr-checkpoint outputs/uco3d_adapointr_teacher_center300_imageonly_canonical_v2/best.pt
  --pointr-root third_party/PoinTr
  --selection-run-dir outputs/uco3d_teacher_gaussian_patch_autoencoder300_v1
  --uco3d-root /root/datasets/uco3d/full
  --uco3d-protocol-dir /root/datasets/uco3d/vggt360_v1
)

date -Is > "$ROOT/started_at.txt"
echo smoke > "$ROOT/status.txt"
env/bin/python -u src/train_full_gaussian_completion_v2.py \
  "${COMMON[@]}" --output "$SMOKE" --train-scenes 2 --steps 4 \
  --query-count 128 --visible-count 384 --hidden-count 768 \
  --render-long-side 96 --storage-long-side 128 --learning-rate 2e-4 \
  --checkpoint-every 4 --smoke > "$SMOKE/run.log" 2>&1

echo gate300 > "$ROOT/status.txt"
env/bin/python -u src/train_full_gaussian_completion_v2.py \
  "${COMMON[@]}" --output "$GATE" --record-source selected \
  --train-scenes 300 --validation-scenes 30 --steps 40000 \
  --query-count 1024 --visible-count 512 --hidden-count 2048 \
  --render-long-side 128 --storage-long-side 160 --learning-rate 8e-5 \
  --checkpoint-every 1000 \
  --teacher-n1-checkpoint outputs/uco3d_teacher_surface_token_flow300_n1_v1/best.pt \
  > "$GATE/run.log" 2>&1

if ! env/bin/python - "$GATE/validation_gate.json" <<'PY'
import json, sys
gate = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({"all_passed": gate["all_passed"], "checks": gate["checks"]}, indent=2))
raise SystemExit(0 if gate["all_passed"] else 42)
PY
then
  echo gate300_failed > "$ROOT/status.txt"
  date -Is > "$ROOT/stopped_at.txt"
  exit 42
fi

echo full7700 > "$ROOT/status.txt"
env/bin/python -u src/train_full_gaussian_completion_v2.py \
  "${COMMON[@]}" --output "$FULL" --record-source protocol \
  --train-scenes 7700 --validation-scenes 300 --steps 200000 \
  --query-count 1024 --visible-count 512 --hidden-count 2048 \
  --render-long-side 128 --storage-long-side 160 --learning-rate 5e-5 \
  --checkpoint-every 2500 --resume "$GATE/last.pt" \
  > "$FULL/run.log" 2>&1

echo completed > "$ROOT/status.txt"
date -Is > "$ROOT/completed_at.txt"
