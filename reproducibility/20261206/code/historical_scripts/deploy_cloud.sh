#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-/data/claim_matching_20261026}
cd "$ROOT"
mkdir -p data/raw data/built data/splits models runs logs outputs .cache/huggingface
if [[ -x .venv/bin/python ]]; then
  echo "Reusing existing isolated Python at $ROOT/.venv"
elif ! python3 -m venv .venv 2>logs/venv_bootstrap_error.log; then
  if [[ ! -x /home/ubuntu/miniforge3/bin/conda ]]; then
    echo "python3-venv is unavailable and Miniforge fallback was not found" >&2
    exit 3
  fi
  # A failed stdlib venv contains no user data; clear only this project-local path.
  if [[ "$ROOT" != "/data/claim_matching_20261026" ]]; then
    echo "refusing fallback cleanup for unexpected root: $ROOT" >&2
    exit 3
  fi
  rm -rf "$ROOT/.venv"
  /home/ubuntu/miniforge3/bin/conda create -y -p "$ROOT/.venv" python=3.11 pip
fi
.venv/bin/python -m pip install --upgrade pip
# Install a CUDA build compatible with the host driver before the locked Python stack.
if ! .venv/bin/python -c 'import torch' >/dev/null 2>&1; then
  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
fi
.venv/bin/pip install -r requirements.lock
.venv/bin/python -m claimmatch --help >/dev/null
echo "Deployment ready at $ROOT"

