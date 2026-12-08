#!/bin/bash
# One task of the mixed-design batch (designs.TASKS), safe to run again after a stop:
#   mix_task.sh RUN
# A mixed design (mix_NN) or noise-field design (nz_NN) is fine-tuned, scored (block a, with its samples) and scored again (block b).
# A run that already exists (the step 1 runs, pretrained) only gets block b.
# Each step is skipped when its output exists; the trainer and the scorer continue a stopped step.
set -euo pipefail
cd "$(dirname "$0")"
run=$1
ROOT=/mnt/data/nathan.reilly/image-proxy
PY=../proxy-model/.venv/bin/python
STEPS=$($PY -c "import designs; print(designs.STEPS)")
L=$ROOT/runs/$run
mkdir -p "$L"
echo "$(date +%F\ %T) $run on $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} (job ${SLURM_JOB_ID:-none}, restart ${SLURM_RESTART_COUNT:-0})" | tee -a "$L/task.log"
if [[ $run == mix_* || $run == nz_* || $run == nw_* ]]; then
  [ -f "$L/lora_step$STEPS.pt" ] || $PY train_lora.py "$run" >> "$L/train.log" 2>&1
  [ -f "$ROOT/scores/$run.npz" ] || $PY score.py "$run" >> "$L/score.log" 2>&1
fi
[ -f "$ROOT/scores_b/$run.npz" ] || $PY score.py "$run" --block b >> "$L/score_b.log" 2>&1
echo "$(date +%F\ %T) $run done" | tee -a "$L/task.log"
