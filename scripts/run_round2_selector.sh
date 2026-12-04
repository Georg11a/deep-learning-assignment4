#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R2_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R2_PYTHON="${HW4_R2_PYTHON:-${HW4_R1_PYTHON:-${HW4_PYTHON:-python}}}"
R2_CACHE="${HW4_R2_CACHE:-cache/full}"
R2_SOURCE="${HW4_R2_SOURCE:-runs/round1_hard_v1}"
R2_OUT="${HW4_R2_RUNS:-runs/round2_selector_v1}"
R2_DEVICE="${HW4_R2_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p logs
R2_ARGS=(--cache "$R2_CACHE" --source "$R2_SOURCE" --out "$R2_OUT" --device "$R2_DEVICE")
case "$R2_STAGE" in
 smoke)
  R2_COMMAND=run
  R2_ARGS=(--cache "$R2_CACHE" --source "$R2_SOURCE" --out "${HW4_R2_SMOKE_RUNS:-runs/round2_selector_smoke}" --device "$R2_DEVICE" --smoke)
  ;;
 preflight|run|summarize|package)
  R2_COMMAND="$R2_STAGE"
  if [[ -n "${HW4_R2_SEEDS:-}" ]]; then read -r -a R2_SEEDS <<< "$HW4_R2_SEEDS"; R2_ARGS+=(--seeds "${R2_SEEDS[@]}"); fi
  ;;
 *) echo 'Usage: bash scripts/run_round2_selector.sh preflight|smoke|run|summarize|package' >&2; exit 2 ;;
esac
R2_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R2_PYTHON" experiments/selector_round2/run.py "$R2_COMMAND" "${R2_ARGS[@]}" "$@" 2>&1 | tee "logs/round2_selector_${R2_STAGE}_${R2_STAMP}.log"
