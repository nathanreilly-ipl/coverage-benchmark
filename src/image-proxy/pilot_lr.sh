#!/bin/bash
# Pilot: one full-design fine-tune at a given learning rate, scored at two checkpoints on a subset.
#   pilot_lr.sh LR
set -uo pipefail
cd "$(dirname "$0")"
lr=$1; n=_pilot_lr$lr
R=/mnt/data/nathan.reilly/image-proxy; PY=../proxy-model/.venv/bin/python
$PY train_lora.py all_s0 --name $n --lr $lr --save-at 1500 > $R/logs/$n.train.log 2>&1
for s in 1500 3000; do
  $PY score.py all_s0 --lora $R/runs/$n/lora_step$s.pt --limit 60 --out ${n}_s$s > $R/logs/$n.score$s.log 2>&1
done
touch $R/logs/sweep_done_$lr
