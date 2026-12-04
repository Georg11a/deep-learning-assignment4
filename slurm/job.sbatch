#!/usr/bin/env bash
#SBATCH --job-name=hw4_speech
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Partition/account/GPU are supplied by submit.sh, not guessed in this file.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${HW4_ENV:-hw4speech}"
export HF_HOME="${HF_HOME:-$PWD/cache/huggingface}"
export HF_HUB_OFFLINE=1
export NUMBA_CACHE_DIR="$PWD/cache/numba"
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -c "import torch; print('torch',torch.__version__,'CUDA',torch.cuda.is_available())"
if [[ "${1:-}" != summarize ]]; then
  python -c "import torch; assert torch.cuda.is_available(), 'GPU job has no CUDA: repair the environment before running experiments'"
fi
bash scripts/pipeline.sh "${1:?pipeline stage required}"
