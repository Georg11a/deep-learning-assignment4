#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R3_STAGE="${1:-run}"; if [[ $# -gt 0 ]]; then shift; fi
R3_PYTHON="${HW4_R3_PYTHON:-${HW4_R2_PYTHON:-python}}"
R3_SOURCE="${HW4_R3_SOURCE:-runs/round2_selector_v1}"
R3_CACHE="${HW4_R3_CACHE:-cache/full}"
R3_OUT="${HW4_R3_RUNS:-runs/round3_inference_v1}"
R3_DEVICE="${HW4_R3_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
mkdir -p logs
R3_ARGS=(--source "$R3_SOURCE" --cache "$R3_CACHE" --out "$R3_OUT" --device "$R3_DEVICE" --max-minutes "${HW4_R3_MINUTES:-150}")
case "$R3_STAGE" in
  smoke)
    R3_COMMAND=run
    R3_ARGS=(--source "$R3_SOURCE" --cache "$R3_CACHE" --out "${HW4_R3_SMOKE_RUNS:-runs/round3_inference_smoke}" --device "$R3_DEVICE" --smoke --max-minutes 15)
    ;;
  preflight|run|summarize|package) R3_COMMAND="$R3_STAGE" ;;
  *) echo 'Usage: bash scripts/run_round3_inference.sh preflight|smoke|run|summarize|package' >&2; exit 2 ;;
esac
R3_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R3_PYTHON" experiments/inference_round3/run.py "$R3_COMMAND" "${R3_ARGS[@]}" "$@" 2>&1 | tee "logs/round3_inference_${R3_STAGE}_${R3_STAMP}.log"
