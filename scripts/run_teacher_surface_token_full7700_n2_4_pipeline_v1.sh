#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/genvggt360
PIPE="$ROOT/outputs/uco3d_teacher_surface_token_full7700_n2_4_pipeline_v1"
FLOW="$ROOT/outputs/uco3d_teacher_surface_token_flow7700_n1_v2"
BAL="$ROOT/outputs/uco3d_teacher_surface_token_balance7700_n2_4_v1"
mkdir -p "$PIPE" "$FLOW" "$BAL"
echo $$ > "$PIPE/pipeline.pid"
"$ROOT/env/bin/python" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit("[preflight-fail] CUDA GPU is unavailable; no training outputs were produced")
print(f"[preflight-pass] cuda_device={torch.cuda.get_device_name(0)}")
PY
echo "[pipeline] stage=flow7700 start=$(date -Is)"
"$ROOT/scripts/run_teacher_surface_token_flow7700_n1_v2.sh" 2>&1 | tee "$FLOW/run.log"
"$ROOT/env/bin/python" - <<'PY'
import json, math
p='/root/genvggt360/outputs/uco3d_teacher_surface_token_flow7700_n1_v2/summary.json'
s=json.load(open(p))
a=s['best']['aggregate']
for k in ('1','2'):
    x=a[k]
    values=list(x.values())
    if not all(math.isfinite(float(v)) for v in values if isinstance(v,(int,float))):
        raise SystemExit(f'[gate-fail] K{k} contains non-finite metrics')
    if x['completed_render_rgb_object'] > x['visible_render_rgb_object'] + 1e-4:
        raise SystemExit(f'[gate-fail] K{k} RGB regressed')
    if x['completed_soft_alpha_iou'] < x['visible_soft_alpha_iou'] - 1e-4:
        raise SystemExit(f'[gate-fail] K{k} soft-IoU regressed')
print('[gate-pass] full N1 preserves K1/K2 completion; starting N2.4 balance training')
PY
echo "[pipeline] stage=balance7700 start=$(date -Is)"
"$ROOT/scripts/run_teacher_surface_token_balance7700_n2_4_v1.sh" 2>&1 | tee "$BAL/run.log"
echo "[pipeline-complete] time=$(date -Is)"
