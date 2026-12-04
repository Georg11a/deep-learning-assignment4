#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R7_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R7_PYTHON="${HW4_R7_PYTHON:-${HW4_R6_PYTHON:-${HW4_R5_PYTHON:-python}}}"
R7_DEVICE="${HW4_R7_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p logs
R7_ARGS=(--source "${HW4_R7_SOURCE:-runs/round5_controlled_rl_v1}" --round4 "${HW4_R7_ROUND4:-runs/round4_cross_actor_v1}" --out "${HW4_R7_RUNS:-runs/round7_greedy_alignment_v1}" --device "$R7_DEVICE" --max-minutes "${HW4_R7_MINUTES:-120}")
case "$R7_STAGE" in
 smoke) R7_COMMAND=run; R7_ARGS=(--source "${HW4_R7_SMOKE_SOURCE:-runs/round5_controlled_rl_smoke}" --round4 "${HW4_R7_SMOKE_ROUND4:-runs/round4_cross_actor_smoke}" --out "${HW4_R7_SMOKE_RUNS:-runs/round7_greedy_alignment_smoke}" --device "$R7_DEVICE" --smoke --max-minutes 20) ;;
 preflight|bank|train|evaluate|run|summarize|package) R7_COMMAND="$R7_STAGE" ;;
 *) echo 'Usage: preflight|smoke|bank|run|summarize|package' >&2; exit 2 ;;
esac
R7_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R7_PYTHON" experiments/greedy_alignment_round7/run.py "$R7_COMMAND" "${R7_ARGS[@]}" "$@" 2>&1 | tee "logs/round7_greedy_alignment_${R7_STAGE}_${R7_STAMP}.log"
