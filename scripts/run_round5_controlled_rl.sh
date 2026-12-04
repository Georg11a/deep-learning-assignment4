#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R5_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R5_PYTHON="${HW4_R5_PYTHON:-${HW4_R4_PYTHON:-python}}"
R5_SOURCE="${HW4_R5_SOURCE:-runs/round4_cross_actor_v1}"
R5_OUT="${HW4_R5_RUNS:-runs/round5_controlled_rl_v1}"
R5_DEVICE="${HW4_R5_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p logs
R5_ARGS=(--source "$R5_SOURCE" --out "$R5_OUT" --device "$R5_DEVICE" --max-minutes "${HW4_R5_MINUTES:-120}")
case "$R5_STAGE" in
 smoke) R5_COMMAND=run; R5_ARGS=(--source "${HW4_R5_SMOKE_SOURCE:-runs/round4_cross_actor_smoke}" --out "${HW4_R5_SMOKE_RUNS:-runs/round5_controlled_rl_smoke}" --device "$R5_DEVICE" --smoke --max-minutes 20) ;;
 preflight|diagnose|train|evaluate|run|summarize|package) R5_COMMAND="$R5_STAGE" ;;
 *) echo 'Usage: preflight|smoke|diagnose|run|summarize|package' >&2; exit 2 ;;
esac
R5_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R5_PYTHON" experiments/controlled_rl_round5/run.py "$R5_COMMAND" "${R5_ARGS[@]}" "$@" 2>&1 | tee "logs/round5_controlled_rl_${R5_STAGE}_${R5_STAMP}.log"
