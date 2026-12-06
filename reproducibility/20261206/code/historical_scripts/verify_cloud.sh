#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-/data/claim_matching_20261026}
cd "$ROOT"
.venv/bin/python - <<'PY'
import json
import torch
import transformers
import sentence_transformers
import datasets
import accelerate

result = {
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "sentence_transformers": sentence_transformers.__version__,
    "datasets": datasets.__version__,
    "accelerate": accelerate.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_version": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
if torch.cuda.is_available():
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    result["gpu_matmul_checksum"] = float((x @ x.T).sum().item())
print(json.dumps(result, indent=2, sort_keys=True))
PY
PYTHONPATH="$ROOT" .venv/bin/python -m pytest -q tests

