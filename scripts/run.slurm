#!/bin/bash
# sbatch -p <gpu partition> scripts/run.slurm configs/gemma3_4b.yaml [--stage patch ...]
#
# Needs one GPU with at least 24 GB. Resubmit after a timeout: finished stages
# and finished training arms are skipped.
#SBATCH --job-name=provsyc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=provsyc-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
nvidia-smi --query-gpu=name,memory.total --format=csv
srun uv run provsyc run "$@"
