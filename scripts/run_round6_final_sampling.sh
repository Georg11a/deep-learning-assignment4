#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R6_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R6_PYTHON="${HW4_R6_PYTHON:-${HW4_R5_PYTHON:-python}}"
R6_DEVICE="${HW4_R6_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p logs
R6_ARGS=(--source "${HW4_R6_SOURCE:-runs/round5_controlled_rl_v1}" --round4 "${HW4_R6_ROUND4:-runs/round4_cross_actor_v1}" --out "${HW4_R6_RUNS:-runs/round6_final_sampling_v1}" --device "$R6_DEVICE" --max-minutes "${HW4_R6_MINUTES:-120}")
case "$R6_STAGE" in
 smoke) R6_COMMAND=run; R6_ARGS=(--source "${HW4_R6_SMOKE_SOURCE:-runs/round5_controlled_rl_smoke}" --round4 "${HW4_R6_SMOKE_ROUND4:-runs/round4_cross_actor_smoke}" --out "${HW4_R6_SMOKE_RUNS:-runs/round6_final_sampling_smoke}" --device "$R6_DEVICE" --smoke --max-minutes 20) ;;
 preflight|run|summarize|package) R6_COMMAND="$R6_STAGE" ;;
 *) echo 'Usage: preflight|smoke|run|summarize|package' >&2; exit 2 ;;
esac
R6_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R6_PYTHON" experiments/final_sampling_round6/run.py "$R6_COMMAND" "${R6_ARGS[@]}" "$@" 2>&1 | tee "logs/round6_final_sampling_${R6_STAGE}_${R6_STAMP}.log"
