#!/bin/bash
# Wait until every design in designs.py is scored, then build the report.
cd "$(dirname "$0")"
R=/mnt/data/nathan.reilly/image-proxy; PY=../proxy-model/.venv/bin/python
runs=$($PY -c "import designs; print(' '.join(designs.DESIGNS))")
while :; do
  n=0; for r in $runs; do [ -f $R/scores/$r.npz ] || n=$((n+1)); done
  [ $n -eq 0 ] && break
  sleep 120
done
$PY report.py
