#!/bin/bash
# Score the reference clips with one proxy checkpoint, sharded over a pre-emptible Slurm array.
# Each task scores every N-th clip into its own part file and skips clips already scored, so a
# pre-empted task resumes where it stopped. phase2_report.py merges the parts.
#
#   sbatch --array=0-7 --export=ALL,LORA=/mnt/data/.../phase2/dl3dv/lora_step2000.pt,NAME=dl3dv_s2000 src/proxy-model/score_clips.sbatch
#
#SBATCH --job-name=proxy-score
#SBATCH --partition=rtxp6000
#SBATCH --qos=rtx-intern-lowest
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/data/nathan.reilly/proxy-model/phase2/slurm/%x-%A_%a.log

set -euo pipefail
cd /mnt/home/nathan.reilly/projects/coverage-benchmark/src/proxy-model
N=${SLURM_ARRAY_TASK_COUNT:-1}
echo "score $NAME shard ${SLURM_ARRAY_TASK_ID:-0}/$N on $(hostname) (restart ${SLURM_RESTART_COUNT:-0})"
exec .venv/bin/python score_clips.py --lora "$LORA" --name "$NAME" --out /mnt/data/nathan.reilly/proxy-model/phase2/scores \
  --shard "${SLURM_ARRAY_TASK_ID:-0}/$N"
