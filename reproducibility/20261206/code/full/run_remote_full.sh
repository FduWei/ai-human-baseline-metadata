#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/claim_matching_ai_vs_human_full_20261124
SAMPLE_ROOT=/data/claim_matching_ai_vs_human_20261111
PYTHON=/data/claim_matching_20261026/.venv/bin/python
LOG="$ROOT/full_run.log"

mkdir -p "$ROOT/work"
echo $$ > "$ROOT/full_run.pid"
export PYTHONPATH="$SAMPLE_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -Is)] prepare full 1800-run dataset"
cd "$ROOT"
"$PYTHON" code/prepare_full.py \
  --full-zip input/1800_rounds.zip \
  --baseline-zip input/human_baseline_ac.zip \
  --output-dir work

echo "[$(date -Is)] predict with frozen fine-tuned model, batch size 128"
"$PYTHON" -m claimmatch predict \
  --model "$SAMPLE_ROOT/finetuned/best" \
  --input "$ROOT/work/candidate_pairs.jsonl" \
  --output "$ROOT/work/predictions.jsonl" \
  --batch-size 128 \
  --max-length 256 \
  --symmetric

THRESHOLD=$("$PYTHON" -c "import json; print(json.load(open('$SAMPLE_ROOT/work/threshold.json'))['threshold'])")
echo "[$(date -Is)] summarize at threshold=$THRESHOLD"
"$PYTHON" code/summarize_full.py --work-dir work --threshold "$THRESHOLD"

echo "[$(date -Is)] checksums"
cd "$ROOT/work"
sha256sum full_selection_manifest.json predictions.jsonl comparison_summary.json \
  per_run_comparison.csv aggregate_by_level.csv aggregate_by_paper_group_model.csv \
  aggregate_by_model_condition_tier.csv aggregate_by_model_group.csv aggregate_by_paper.csv \
  AI_vs_HUMAN_FULL_REPORT_20261124.md > SHA256SUMS.txt
echo "[$(date -Is)] complete"
