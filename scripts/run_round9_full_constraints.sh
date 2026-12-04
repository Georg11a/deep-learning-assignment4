#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R9_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R9_PYTHON="${HW4_R9_PYTHON:-${HW4_R8_PYTHON:-python}}"
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
R9_ARGS=(--source "${HW4_R9_SOURCE:-runs/round7_greedy_alignment_v1}" --parent "${HW4_R9_PARENT:-runs/round5_controlled_rl_v1}" --round4 "${HW4_R9_ROUND4:-runs/round4_cross_actor_v1}" --round8 "${HW4_R9_ROUND8:-runs/round8_query_constraints_v1}" --out "${HW4_R9_RUNS:-runs/round9_full_constraints_v1}" --device "${HW4_R9_DEVICE:-cuda}" --max-minutes "${HW4_R9_MINUTES:-120}")
case "$R9_STAGE" in
 smoke) R9_COMMAND=run; R9_ARGS=(--source "${HW4_R9_SMOKE_SOURCE:-runs/round7_greedy_alignment_smoke}" --parent "${HW4_R9_SMOKE_PARENT:-runs/round5_controlled_rl_smoke}" --round4 "${HW4_R9_SMOKE_ROUND4:-runs/round4_cross_actor_smoke}" --round8 "${HW4_R9_SMOKE_ROUND8:-runs/round8_query_constraints_smoke}" --out "${HW4_R9_SMOKE_RUNS:-runs/round9_full_constraints_smoke}" --device "${HW4_R9_DEVICE:-cuda}" --smoke --max-minutes 30) ;;
 preflight|extract|solve|cores|run|summarize|package) R9_COMMAND="$R9_STAGE" ;;
 *) echo 'Usage: preflight|smoke|extract|solve|cores|run|summarize|package' >&2; exit 2 ;;
esac
R9_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R9_PYTHON" experiments/full_constraints_round9/run.py "$R9_COMMAND" "${R9_ARGS[@]}" "$@" 2>&1 | tee "logs/round9_full_constraints_${R9_STAGE}_${R9_STAMP}.log"
