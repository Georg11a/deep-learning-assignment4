#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R4_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R4_PYTHON="${HW4_R4_PYTHON:-${HW4_R3_PYTHON:-${HW4_R2_PYTHON:-python}}}"
R4_CACHE="${HW4_R4_CACHE:-cache/full}"
R4_OUT="${HW4_R4_RUNS:-runs/round4_cross_actor_v1}"
R4_DEVICE="${HW4_R4_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p logs
R4_ARGS=(--cache "$R4_CACHE" --out "$R4_OUT" --device "$R4_DEVICE" --max-minutes "${HW4_R4_MINUTES:-120}")
case "$R4_STAGE" in
  smoke)
    R4_COMMAND=run
    R4_ARGS=(--cache "$R4_CACHE" --out "${HW4_R4_SMOKE_RUNS:-runs/round4_cross_actor_smoke}" --device "$R4_DEVICE" --smoke --max-minutes 20)
    ;;
  preflight|prepare|train|evaluate|run|summarize|package) R4_COMMAND="$R4_STAGE" ;;
  *) echo 'Usage: bash scripts/run_round4_cross_actor.sh preflight|smoke|run|summarize|package' >&2; exit 2 ;;
esac
R4_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R4_PYTHON" experiments/cross_actor_round4/run.py "$R4_COMMAND" "${R4_ARGS[@]}" "$@" 2>&1 | tee "logs/round4_cross_actor_${R4_STAGE}_${R4_STAMP}.log"
