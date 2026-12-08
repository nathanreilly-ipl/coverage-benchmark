#!/bin/bash
# The mixed-design batch on the pre-emptible queue: one array task per entry of designs.TASKS
# (30 mixed designs, then block b for the 16 runs that already exist). A pre-empted task is put back
# in the queue and continues where it stopped (mix_task.sh).
#
#   sbatch --array=0-45 src/image-proxy/mix.sbatch
#   sbatch --array=0-25 --export=ALL,LIST=NOISE_TASKS src/image-proxy/mix.sbatch     (the noise-field designs)
#
#SBATCH --job-name=img-mix
#SBATCH --partition=rtxp6000
#SBATCH --qos=rtx-intern-lowest
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/mnt/data/nathan.reilly/image-proxy/logs/slurm/%x-%A_%a.log

set -euo pipefail
cd /mnt/home/nathan.reilly/projects/coverage-benchmark/src/image-proxy
run=$(../proxy-model/.venv/bin/python -c "import designs; print(designs.${LIST:-TASKS}[$SLURM_ARRAY_TASK_ID])")
exec ./mix_task.sh "$run"
