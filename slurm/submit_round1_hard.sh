#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${HW4_ACCOUNT:?Set HW4_ACCOUNT to your existing authorized allocation account}"
R1_STAGE="${1:-run}"
[[ "$R1_STAGE" == run || "$R1_STAGE" == smoke ]] || { echo 'Submit run or smoke only' >&2; exit 2; }
R1_INTERPRETER="${HW4_R1_PYTHON:-${HW4_PYTHON:-python}}"
export HW4_R1_PYTHON="$(command -v "$R1_INTERPRETER")"
"$HW4_R1_PYTHON" -c 'import torch, numpy, sklearn; print("Using existing environment:", __import__("sys").executable)'
mkdir -p logs
sbatch --parsable --export=ALL --account="$HW4_ACCOUNT" --partition="${HW4_GPU_PARTITION:-gpu}" \
  --gres="${HW4_R1_GRES:-gpu:1}" slurm/round1_hard.sbatch "$R1_STAGE"
