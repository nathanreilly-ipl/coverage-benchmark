#!/bin/bash
# One GPU's queue of image-proxy runs, as a command process-host can keep going:
#   run_lane.sh GPU_SLOT RUN [RUN ...]
# For each RUN (a designs.py name) in turn: fine-tune it, then score it and write its samples. A run
# that already has its LoRA or its scores is skipped, so a restarted lane continues where it stopped.
#
# Queue the lanes on the proxy host (4 GPUs; settings in ../proxy-model/process-host.toml):
#   export PROCESS_HOST_CONFIG=$PWD/../proxy-model/process-host.toml PROCESS_HOST_DIR=/mnt/data/nathan.reilly/proxy-model/process-host
#   process-host add img_lane0 --cwd $PWD -- ./run_lane.sh 0 all_s0 no_bedroom_s0 ...
set -euo pipefail
cd "$(dirname "$0")"
slot=$1; shift
ROOT=/mnt/data/nathan.reilly/image-proxy
PY=../proxy-model/.venv/bin/python
STEPS=$($PY -c "import designs; print(designs.STEPS)")

IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "$slot" -ge "${#gpus[@]}" ]; then
  echo "GPU slot $slot, but this job has ${#gpus[@]} GPU(s): '${CUDA_VISIBLE_DEVICES:-}'" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=${gpus[$slot]}
echo "lane $slot on $(hostname), GPU $CUDA_VISIBLE_DEVICES: $*"

for run in "$@"; do
  mkdir -p "$ROOT/runs/$run"
  if [ ! -f "$ROOT/runs/$run/lora_step$STEPS.pt" ]; then
    $PY train_lora.py "$run" --save-at 3000 > "$ROOT/runs/$run/train.log" 2>&1
  fi
  if [ ! -f "$ROOT/scores/$run.npz" ]; then
    $PY score.py "$run" > "$ROOT/runs/$run/score.log" 2>&1
  fi
  echo "$run done at $(date +%H:%M:%S)"
done
