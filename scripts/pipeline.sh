#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$PWD/cache/numba}"
export HF_HOME="${HF_HOME:-$PWD/cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/cache/matplotlib}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$PWD/cache/pycache}"
PYTHON="${HW4_PYTHON:-python}"
STAGE="${1:?Usage: bash scripts/pipeline.sh prepare|main|ablations|rl|evaluate|summarize|smoke}"
CACHE="${HW4_CACHE:-cache/full}"
RUNS="${HW4_RUNS:-runs/full}"
SEEDS="${HW4_SEEDS:-7 11 23}"
SPLIT="${HW4_EVAL_SPLIT:-val}"
mkdir -p "$RUNS" logs
train_one() {
  local config="$1" seed="$2"
  if [[ -f "$RUNS/${config}_s${seed}/run_info.json" ]]; then
    echo "Keeping completed checkpoint $RUNS/${config}_s${seed}/best.pt"
  else
    "$PYTHON" -m speechlab.train --cache "$CACHE" --config "configs/$config.json" --out "$RUNS/${config}_s${seed}" --seed "$seed"
  fi
}
case "$STAGE" in
  prepare)
    : "${HW4_AUDIO:?Set HW4_AUDIO to the CREMA-D WAV directory}"
    "$PYTHON" -m speechlab.features extract --audio "$HW4_AUDIO" --out "$CACHE"
    if [[ ! -f "$CACHE/pca_info.json" ]]; then "$PYTHON" -m speechlab.features pca --cache "$CACHE"; fi
    "$PYTHON" -m speechlab.evidence --cache "$CACHE" --audio "$HW4_AUDIO"
    ;;
  main|ablations)
    if [[ "$STAGE" == main ]]; then MODELS="M1_mean M2_attention M3_slots M4_evidence"; else MODELS="A_whole A_random_neg A_contrast A_k8"; fi
    for model in $MODELS; do for seed in $SEEDS; do train_one "$model" "$seed"; done; done
    ;;
  rl)
    for seed in $SEEDS; do for prerequisite in M1_mean M2_attention M3_slots M4_evidence; do
      [[ -f "$RUNS/${prerequisite}_s${seed}/run_info.json" ]] || { echo "Complete main stage first: $prerequisite seed $seed" >&2; exit 2; }
    done; done
    for seed in $SEEDS; do
      train_one R0_recurrent "$seed"
      for mode in R1_reward R2_reward_evidence; do
        weight=0; [[ "$mode" != R2_reward_evidence ]] || weight=.1
        if [[ ! -f "$RUNS/${mode}_s${seed}/run_info.json" ]]; then
          "$PYTHON" -m speechlab.rl --cache "$CACHE" --init "$RUNS/R0_recurrent_s${seed}/best.pt" --out "$RUNS/${mode}_s${seed}" --seed "$seed" --lambda-ev "$weight"
        fi
      done
    done
    ;;
  evaluate)
    if [[ "$SPLIT" == test && ! -f "$RUNS/FINAL_SELECTION.json" ]]; then
      echo 'Freeze the validation-based deployment selection before test evaluation (scripts/freeze_selection.py).' >&2; exit 2
    fi
    for seed in $SEEDS; do
      for baseline in B C; do
        "$PYTHON" -m speechlab.evaluate --cache "$CACHE" --baseline "$baseline" --seed "$seed" --split "$SPLIT" --gain --out "$RUNS/M0_${baseline}_s${seed}/eval_$SPLIT"
      done
    done
    for ck in "$RUNS"/*/best.pt; do
      [[ -f "$ck" ]] || continue
      dir="$(dirname "$ck")"; seed="${dir##*_s}"
      "$PYTHON" -m speechlab.evaluate --cache "$CACHE" --checkpoint "$ck" --seed "$seed" --split "$SPLIT" --gain --out "$dir/eval_$SPLIT"
      if [[ "$dir" == *R0_recurrent* ]]; then
        "$PYTHON" -m speechlab.evaluate --cache "$CACHE" --checkpoint "$ck" --seed "$seed" --split "$SPLIT" --hard --gain --out "${dir/R0_recurrent/R0_hard}/eval_$SPLIT"
      fi
    done
    ;;
  gain)
    : "${HW4_AUDIO:?Set HW4_AUDIO to the CREMA-D WAV directory}"
    "$PYTHON" -m speechlab.gain --cache "$CACHE" --audio "$HW4_AUDIO" --split "$SPLIT"
    ;;
  summarize)
    "$PYTHON" -m speechlab.summarize --runs "$RUNS" --split "$SPLIT" --out "reports/${SPLIT}_$(basename "$RUNS")"
    ;;
  smoke)
    : "${HW4_AUDIO:?Set HW4_AUDIO to the CREMA-D WAV directory}"
    "$PYTHON" -m unittest discover -s tests -v
    CACHE="cache/smoke";RUNS="runs/smoke"
    "$PYTHON" -m speechlab.features extract --audio "$HW4_AUDIO" --out "$CACHE" --smoke-actors 2
    if [[ ! -f "$CACHE/pca_info.json" ]]; then "$PYTHON" -m speechlab.features pca --cache "$CACHE" --dim 32; fi
    "$PYTHON" -m speechlab.evidence --cache "$CACHE" --audio "$HW4_AUDIO"
    for model in M1_mean M2_attention M3_slots M4_evidence A_whole A_random_neg A_contrast R0_recurrent; do
      if [[ ! -f "$RUNS/${model}_s7/best.pt" ]]; then
        "$PYTHON" -m speechlab.train --cache "$CACHE" --config "configs/$model.json" --out "$RUNS/${model}_s7" --seed 7 --epochs 2
      fi
    done
    for mode in R1_reward R2_reward_evidence; do
      weight=0; [[ "$mode" != R2_reward_evidence ]] || weight=.1
      if [[ ! -f "$RUNS/${mode}_s7/best.pt" ]]; then
        "$PYTHON" -m speechlab.rl --cache "$CACHE" --init "$RUNS/R0_recurrent_s7/best.pt" --out "$RUNS/${mode}_s7" --seed 7 --lambda-ev "$weight" --epochs 1 --group 4
      fi
    done
    export HW4_CACHE="$CACHE" HW4_RUNS="$RUNS" HW4_SEEDS=7 HW4_EVAL_SPLIT=val
    bash scripts/pipeline.sh evaluate
    bash scripts/pipeline.sh summarize
    "$PYTHON" -m unittest discover -s tests -v
    ;;
  *) echo "Unknown stage $STAGE" >&2; exit 2 ;;
esac
