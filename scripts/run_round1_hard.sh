#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R1_STAGE="${1:-run}"
if [[ $# -gt 0 ]]; then shift; fi
R1_PYTHON="${HW4_R1_PYTHON:-${HW4_PYTHON:-python}}"
R1_CACHE="${HW4_R1_CACHE:-cache/full}"
R1_PARENTS="${HW4_R1_PARENTS:-runs/full}"
R1_OUT="${HW4_R1_RUNS:-runs/round1_hard_v1}"
R1_DEVICE="${HW4_R1_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p logs
R1_ARGS=(--cache "$R1_CACHE" --parents "$R1_PARENTS" --out "$R1_OUT" --device "$R1_DEVICE")
case "$R1_STAGE" in
  smoke)
    R1_ARGS=(--cache "$R1_CACHE" --parents "$R1_PARENTS" --out "${HW4_R1_SMOKE_RUNS:-runs/round1_hard_smoke}" --device "$R1_DEVICE" --smoke)
    R1_COMMAND=run
    ;;
  preflight|run|summarize|package)
    R1_COMMAND="$R1_STAGE"
    if [[ -n "${HW4_R1_SEEDS:-}" ]]; then
      read -r -a R1_SEED_ARRAY <<< "$HW4_R1_SEEDS"
      R1_ARGS+=(--seeds "${R1_SEED_ARRAY[@]}")
    fi
    ;;
  *) echo 'Usage: bash scripts/run_round1_hard.sh preflight|smoke|run|summarize|package' >&2; exit 2 ;;
esac
R1_STAMP="$(date -u '+%Y%m%d_%H%M%SUTC')"
"$R1_PYTHON" experiments/hard_readout_round1/run.py "$R1_COMMAND" "${R1_ARGS[@]}" "$@" 2>&1 | tee "logs/round1_hard_${R1_STAGE}_${R1_STAMP}.log"
