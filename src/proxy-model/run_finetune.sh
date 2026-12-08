#!/bin/bash
# One fine-tune from start to scored, as a command process-host can keep going:
#   run_finetune.sh GPU_SLOT RUN DESIGN [train_lora.py options ...]
#
# - Trains RUN on the GPU_SLOT-th GPU of the job it runs in (train_lora.py resumes from its saved
#   state, so a restart continues the run).
# - Then submits the scoring of its final checkpoint as a pre-emptible array (score_clips.sbatch),
#   once.
# Exits 0 when both are done. An interrupted run exits non-zero and is started again by the host.
#
# Queue it on the proxy host (4 GPUs, rtx-intern; settings in process-host.toml):
#   export PROCESS_HOST_CONFIG=$PWD/process-host.toml PROCESS_HOST_DIR=/mnt/data/nathan.reilly/proxy-model/process-host
#   process-host add dreamssl_rot --cwd $PWD -- ./run_finetune.sh 0 dreamssl_rot dreamssl --kinds rotation
set -euo pipefail
cd "$(dirname "$0")"
slot=$1; run=$2; design=$3; shift 3
STEPS=2000
P2=/mnt/data/nathan.reilly/proxy-model/phase2

IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "$slot" -ge "${#gpus[@]}" ]; then
  echo "GPU slot $slot, but this job has ${#gpus[@]} GPU(s): '${CUDA_VISIBLE_DEVICES:-}'" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=${gpus[$slot]}
echo "run $run on $(hostname), GPU $CUDA_VISIBLE_DEVICES (slot $slot)"

if [ ! -f "$P2/$run/lora_step$STEPS.pt" ]; then
  .venv/bin/python train_lora.py "$design" --run "$run" --steps $STEPS --accum 4 "$@"
fi
if [ ! -f "$P2/$run/scoring_submitted" ]; then
  mkdir -p "$P2/slurm"
  env -u CUDA_VISIBLE_DEVICES sbatch --parsable --array=0-7 \
    --export=ALL,LORA="$P2/$run/lora_step$STEPS.pt",NAME="${run}_s$STEPS" score_clips.sbatch > "$P2/$run/scoring_submitted.tmp"
  mv "$P2/$run/scoring_submitted.tmp" "$P2/$run/scoring_submitted"
  echo "scoring submitted: job $(cat "$P2/$run/scoring_submitted")"
fi
