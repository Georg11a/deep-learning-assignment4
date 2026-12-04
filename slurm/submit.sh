#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HW4_ACCOUNT:?Set HW4_ACCOUNT to your authorized UVA allocation}"
stage="${1:?stage: smoke prepare main ablations rl evaluate summarize}"
mkdir -p logs
extra=()
if [[ -n "${HW4_DEPENDENCY:-}" ]]; then extra+=("--dependency=afterok:$HW4_DEPENDENCY"); fi
if [[ "$stage" == summarize ]]; then
  sbatch --parsable --account="$HW4_ACCOUNT" --partition="${HW4_CPU_PARTITION:-standard}" "${extra[@]}" slurm/job.sbatch "$stage"
else
  sbatch --parsable --account="$HW4_ACCOUNT" --partition="${HW4_GPU_PARTITION:-gpu}" --gres=gpu:1 "${extra[@]}" slurm/job.sbatch "$stage"
fi
