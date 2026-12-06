#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-/data/claim_matching_20261026}
cd "$ROOT"
mkdir -p runs/synthetic_smoke .cache/huggingface
export HF_HOME="$ROOT/.cache/huggingface"
REVISION=$(.venv/bin/python - <<'PY'
from huggingface_hub import model_info
print(model_info("BAAI/bge-reranker-v2-m3").sha)
PY
)
echo "$REVISION" > runs/synthetic_smoke/model_revision.txt
.venv/bin/python -m claimmatch predict \
  --model BAAI/bge-reranker-v2-m3 \
  --revision "$REVISION" \
  --input tests/smoke_pairs.jsonl \
  --output runs/synthetic_smoke/predictions.jsonl \
  --batch-size 128 \
  --max-length 128 \
  --symmetric
echo "Synthetic smoke only; never report these two examples as experiment metrics."

