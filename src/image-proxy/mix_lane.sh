#!/bin/bash
# Work through the mixed-design batch on this machine's GPU, alongside the Slurm array (mix.sbatch):
#   mix_lane.sh [ARRAY_JOB_ID]
# Takes the first unfinished task that no array task is running. If that task is still waiting in the
# queue, its array task is cancelled first, so a run is never made twice at once. A task stopped
# elsewhere is continued from its saved state. Ends when every task has its block b scores.
set -uo pipefail
cd "$(dirname "$0")"
job=${1:-}
ROOT=/mnt/data/nathan.reilly/image-proxy
mapfile -t tasks < <(../proxy-model/.venv/bin/python -c "import designs; print('\n'.join(designs.TASKS))")
declare -A failed
while :; do
  left=0; ran=0; bad=0
  for i in "${!tasks[@]}"; do
    run=${tasks[$i]}
    [ -f "$ROOT/scores_b/$run.npz" ] && continue
    left=$((left + 1))
    if [ -n "${failed[$run]:-}" ]; then bad=$((bad + 1)); continue; fi
    if [ -n "$job" ]; then
      st=$(squeue -h -j "${job}_$i" -o %T 2>/dev/null | head -1)
      case "$st" in
        "") ;;
        PENDING) scancel "${job}_$i"; echo "took $run from the queue" ;;
        *) continue ;;
      esac
    fi
    if ./mix_task.sh "$run"; then ran=1; else failed[$run]=1; echo "FAILED $run (see $ROOT/runs/$run)"; fi
    break
  done
  [ "$left" -eq "$bad" ] && break          # nothing left, or only tasks that failed here
  [ "$ran" -eq 0 ] && sleep 60
done
echo "$(date +%F\ %T) lane finished; failed: ${!failed[*]}"
