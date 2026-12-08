#!/bin/bash
# Rebuild the step 1b report every 30 minutes while the mixed-design batch runs, and once more when
# every task (designs.TASKS) has its block b scores.
cd "$(dirname "$0")"
R=/mnt/data/nathan.reilly/image-proxy; PY=../proxy-model/.venv/bin/python
runs=$($PY -c "import designs; print(' '.join(designs.TASKS))")
while :; do
  n=0; for r in $runs; do [ -f $R/scores_b/$r.npz ] || n=$((n+1)); done
  $PY mix_report.py
  [ $n -eq 0 ] && break
  sleep 1800
done
echo "$(date +%F\ %T) all scored"
