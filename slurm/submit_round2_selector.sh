#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${HW4_ACCOUNT:?Use your existing authorized allocation account}"
R2_STAGE="${1:-run}"
[[ "$R2_STAGE" == run || "$R2_STAGE" == smoke ]] || { echo 'Submit run or smoke' >&2; exit 2; }
R2_INTERPRETER="${HW4_R2_PYTHON:-${HW4_R1_PYTHON:-${HW4_PYTHON:-python}}}"
export HW4_R2_PYTHON="$(command -v "$R2_INTERPRETER")"
"$HW4_R2_PYTHON" -c 'import torch; print("Environment:", __import__("sys").executable, "torch", torch.__version__)'
mkdir -p logs
sbatch --parsable --export=ALL --account="$HW4_ACCOUNT" --partition="${HW4_GPU_PARTITION:-gpu}" --gres="${HW4_R2_GRES:-gpu:1}" slurm/round2_selector.sbatch "$R2_STAGE"
