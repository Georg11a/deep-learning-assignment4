#!/usr/bin/env bash
#SBATCH --job-name=hw4_selector_r2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/round2_selector_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${HW4_R2_PYTHON:?Use slurm/submit_round2_selector.sh from your round-one environment}"
export HW4_R2_DEVICE=cuda
"$HW4_R2_PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
bash scripts/run_round2_selector.sh "${1:-run}"
