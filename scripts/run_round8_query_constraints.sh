#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R8_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R8_PYTHON="${HW4_R8_PYTHON:-${HW4_R7_PYTHON:-python}}"
R8_DEVICE="${HW4_R8_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
R8_ARGS=(--source "${HW4_R8_SOURCE:-runs/round7_greedy_alignment_v1}" --parent "${HW4_R8_PARENT:-runs/round5_controlled_rl_v1}" --round4 "${HW4_R8_ROUND4:-runs/round4_cross_actor_v1}" --out "${HW4_R8_RUNS:-runs/round8_query_constraints_v1}" --device "$R8_DEVICE" --max-minutes "${HW4_R8_MINUTES:-120}")
case "$R8_STAGE" in
 smoke) R8_COMMAND=run; R8_ARGS=(--source "${HW4_R8_SMOKE_SOURCE:-runs/round7_greedy_alignment_smoke}" --parent "${HW4_R8_SMOKE_PARENT:-runs/round5_controlled_rl_smoke}" --round4 "${HW4_R8_SMOKE_ROUND4:-runs/round4_cross_actor_smoke}" --out "${HW4_R8_SMOKE_RUNS:-runs/round8_query_constraints_smoke}" --device "$R8_DEVICE" --smoke --max-minutes 20) ;;
 preflight|extract|solve|run|summarize|package) R8_COMMAND="$R8_STAGE" ;;
 *) echo 'Usage: preflight|smoke|extract|solve|run|summarize|package' >&2; exit 2 ;;
esac
R8_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R8_PYTHON" experiments/query_constraints_round8/run.py "$R8_COMMAND" "${R8_ARGS[@]}" "$@" 2>&1 | tee "logs/round8_query_constraints_${R8_STAGE}_${R8_STAMP}.log"
