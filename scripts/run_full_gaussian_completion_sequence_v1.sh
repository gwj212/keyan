#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/genvggt360
SEQ="$ROOT/outputs/full_gaussian_completion_sequence_v1"
mkdir -p "$SEQ" \
  "$ROOT/outputs/full_gaussian_completion_smoke2_v1" \
  "$ROOT/outputs/full_gaussian_completion_overfit40_v1"
export LD_LIBRARY_PATH="$ROOT/env/lib/python3.10/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"

echo "[$(date -Is)] sequence launcher started" | tee -a "$SEQ/status.log"
while ! "$ROOT/env/bin/python" - <<'PY' >/dev/null 2>&1
import torch
raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 1)
PY
do
  echo "[$(date -Is)] waiting for CUDA device" >> "$SEQ/status.log"
  sleep 60
done

echo "[$(date -Is)] CUDA ready; starting Stage-B smoke" | tee -a "$SEQ/status.log"
bash "$ROOT/scripts/run_full_gaussian_completion_smoke2_v1.sh" \
  > "$ROOT/outputs/full_gaussian_completion_smoke2_v1/run.log" 2>&1

"$ROOT/env/bin/python" - <<'PY'
import json, math
from pathlib import Path
p = Path('/root/genvggt360/outputs/full_gaussian_completion_smoke2_v1/summary.json')
d = json.loads(p.read_text())
last = d['last']
checks = {
    'completed': d.get('completed') is True,
    'finite_loss': math.isfinite(last['loss']),
    'finite_gradient': math.isfinite(last['gradient_norm']) and last['gradient_norm'] > 0,
    'active_opacity': last['completion_opacity_mean'] > 0.01,
    'projected_alpha': last['completion_object_alpha'] > 1e-6,
    'memory_safe': d['peak_gpu_gib'] < 42.0,
}
(p.parent / 'gate.json').write_text(json.dumps(checks, indent=2) + '\n')
if not all(checks.values()):
    raise SystemExit('Stage-B gate failed: ' + json.dumps(checks))
PY

echo "[$(date -Is)] Stage-B passed; starting Stage-C overfit40" | tee -a "$SEQ/status.log"
bash "$ROOT/scripts/run_full_gaussian_completion_overfit40_v1.sh" \
  > "$ROOT/outputs/full_gaussian_completion_overfit40_v1/run.log" 2>&1
echo "[$(date -Is)] Stage-C process completed; manual quality gate required" | tee -a "$SEQ/status.log"
