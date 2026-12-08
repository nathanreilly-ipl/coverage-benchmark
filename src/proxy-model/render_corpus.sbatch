#!/bin/bash
# The corpus renders (render_corpus.py) as a Slurm array: each task is one GPU running 4 Blender
# workers. Tasks start at different scenes and claim scenes atomically, so they never duplicate
# work; scenes already done are skipped. Pre-emptible (rtx-intern-lowest), as dream-ssl's corpus
# job: a pre-empted task is requeued, and its half-rendered scene is taken over once its claim goes
# stale (render_corpus.STALE_S).
#
#   sbatch --array=0-15 src/proxy-model/render_corpus.sbatch
#
#SBATCH --job-name=proxy-render
#SBATCH --partition=rtxp6000
#SBATCH --qos=rtx-intern-lowest
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/data/nathan.reilly/proxy-model/synth_dreamssl/slurm/%x-%A_%a.log

set -euo pipefail
cd /mnt/home/nathan.reilly/projects/coverage-benchmark/src/proxy-model
N=${SLURM_ARRAY_TASK_COUNT:-1}
echo "task ${SLURM_ARRAY_TASK_ID:-0}/$N on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?} (restart ${SLURM_RESTART_COUNT:-0})"
exec .venv/bin/python render_corpus.py --workers 4 --shard "${SLURM_ARRAY_TASK_ID:-0}/$N"
