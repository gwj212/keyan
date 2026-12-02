#!/usr/bin/env bash
set -euo pipefail

OUT=/root/genvggt360/outputs/uco3d_adapointr_vggt_gaussian_bridge300_imageonly_v3
if [[ -f "$OUT/train.pid" ]]; then
  oldpid=$(<"$OUT/train.pid")
  if [[ -n "$oldpid" ]] && kill -0 "$oldpid" 2>/dev/null; then
    echo "ACTIVE_PID=$oldpid"
    exit 3
  fi
fi
rm -rf "$OUT"
mkdir -p "$OUT"
nohup /root/genvggt360/scripts/run_adapointr_vggt_imageonly300_v3.sh \
  > "$OUT/run.log" 2>&1 &
pid=$!
echo "$pid" > "$OUT/train.pid"
sleep 3
echo "PID=$pid"
ps -p "$pid" -o pid,stat,etime,%cpu,%mem,cmd
tail -n 10 "$OUT/run.log"
