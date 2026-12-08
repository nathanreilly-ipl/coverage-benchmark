#!/bin/bash
# One proxy fine-tune (train_lora.py) as a pre-emptible Slurm job. The trainer saves its state every
# 100 steps and resumes from it, with the same samples and noise, so a pre-empted and requeued job
# loses at most 100 steps. Several fine-tunes (ablations, seeds) can run at once.
#
#   sbatch --export=ALL,DESIGN=dreamssl,RUN=dreamssl_no_bedroom,ARGS="--exclude-groups bedroom" src/proxy-model/train_lora.sbatch
#
#SBATCH --job-name=proxy-train
#SBATCH --partition=rtxp6000
#SBATCH --qos=rtx-intern-lowest
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/data/nathan.reilly/proxy-model/phase2/slurm/%x-%j.log

set -euo pipefail
cd /mnt/home/nathan.reilly/projects/coverage-benchmark/src/proxy-model
echo "train $DESIGN as ${RUN:-$DESIGN} on $(hostname) (restart ${SLURM_RESTART_COUNT:-0})"
exec .venv/bin/python train_lora.py "$DESIGN" --run "${RUN:-$DESIGN}" --steps 2000 --accum 4 ${ARGS:-}
