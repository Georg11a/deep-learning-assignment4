#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HOME="$PWD/cache/huggingface"
export NUMBA_CACHE_DIR="$PWD/cache/numba"
export MPLCONFIGDIR="$PWD/cache/matplotlib"
if [[ -x .venv/bin/python ]]; then
  HW4_APP_PYTHON="${HW4_PYTHON:-$PWD/.venv/bin/python}"
else
  HW4_APP_PYTHON="${HW4_PYTHON:-python}"
fi
exec "$HW4_APP_PYTHON" -m streamlit run app.py --server.address 127.0.0.1 --server.port "${HW4_APP_PORT:-8501}" --server.headless true --browser.gatherUsageStats false
