#!/bin/bash
# Pilot: one full-design fine-tune with given settings, scored on a subset at its last step (and at
# 3,000 when it runs longer). For process-host: pilot.sh GPU_SLOT NAME STEPS LR SCHED
set -uo pipefail
cd "$(dirname "$0")"
slot=$1; n=_pilot_$2; steps=$3; lr=$4; sched=$5
R=/mnt/data/nathan.reilly/image-proxy; PY=../proxy-model/.venv/bin/python
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
export CUDA_VISIBLE_DEVICES=${gpus[$slot]}
if [ ! -f $R/runs/$n/lora_step$steps.pt ]; then
  $PY train_lora.py all_s0 --name $n --steps $steps --lr $lr --sched $sched --save-at 3000 > $R/logs/$n.train.log 2>&1 || exit 1
fi
for s in 3000 $steps; do
  [ -f $R/scores/${n}_s$s.npz ] || $PY score.py all_s0 --lora $R/runs/$n/lora_step$s.pt --limit 60 --out ${n}_s$s > $R/logs/$n.score$s.log 2>&1 || exit 1
done
