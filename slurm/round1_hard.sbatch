#!/usr/bin/env bash
#SBATCH --job-name=hw4_hard_r1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/round1_hard_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${HW4_R1_PYTHON:?Submit via slurm/submit_round1_hard.sh from the activated environment}"
export HW4_R1_DEVICE=cuda
"$HW4_R1_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "Allocated job has no CUDA"; print(torch.__version__, torch.cuda.get_device_name(0))'
bash scripts/run_round1_hard.sh "${1:-run}"
