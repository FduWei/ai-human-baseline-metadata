#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:?usage: bash scripts/run_all.sh configs/experiment.env}
if [[ ! -f "$CONFIG" ]]; then
  echo "missing config: $CONFIG" >&2
  exit 2
fi
set -a
source "$CONFIG"
set +a

required=(PROJECT_ROOT PYTHON RUN1_JSONL RUN2_JSONL HUMAN_TREE_JSONL GENERATED_TREE_JSONL MODEL_ID MODEL_REVISION)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "missing required config variable: $name" >&2
    exit 2
  fi
done
if [[ "$MODEL_REVISION" == "REPLACE_WITH_HF_COMMIT_HASH" || "$MODEL_REVISION" == "main" ]]; then
  echo "MODEL_REVISION must be a reviewed immutable commit hash" >&2
  exit 2
fi
for path in "$RUN1_JSONL" "$RUN2_JSONL" "$HUMAN_TREE_JSONL" "$GENERATED_TREE_JSONL"; do
  if [[ ! -f "$path" ]]; then
    echo "missing required input: $path" >&2
    exit 2
  fi
done

cd "$PROJECT_ROOT"
mkdir -p data/built data/splits models runs/baseline runs/finetuned logs outputs

"$PYTHON" -m claimmatch build-pairs --run1 "$RUN1_JSONL" --run2 "$RUN2_JSONL" --output-dir data/built
"$PYTHON" -m claimmatch split --pairs data/built/pairs.jsonl --output-dir data/splits --seed "$SEED" --train-papers "$TRAIN_PAPERS" --val-papers "$VAL_PAPERS" --test-papers "$TEST_PAPERS"

"$PYTHON" -m claimmatch predict --model "$MODEL_ID" --revision "$MODEL_REVISION" --input data/splits/val.jsonl --output runs/baseline/val_predictions.jsonl --batch-size "$INFERENCE_BATCH_SIZE" --max-length "$MAX_LENGTH" --symmetric
"$PYTHON" -m claimmatch tune-threshold --predictions runs/baseline/val_predictions.jsonl --output runs/baseline/threshold.json

"$PYTHON" -m claimmatch train --model "$MODEL_ID" --revision "$MODEL_REVISION" --train data/splits/train.jsonl --validation data/splits/val.jsonl --output-dir runs/finetuned --epochs "$EPOCHS" --batch-size "$TRAIN_BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --learning-rate "$LEARNING_RATE" --max-length "$MAX_LENGTH" --seed "$SEED"
"$PYTHON" -m claimmatch predict --model runs/finetuned/best --input data/splits/val.jsonl --output runs/finetuned/val_predictions.jsonl --batch-size "$INFERENCE_BATCH_SIZE" --max-length "$MAX_LENGTH" --symmetric
"$PYTHON" -m claimmatch tune-threshold --predictions runs/finetuned/val_predictions.jsonl --output runs/finetuned/threshold.json
# 到此为止两个模型、两个阈值都已冻结；测试集随后在同一不可交互脚本中一次性评估，
# 避免先看基线测试结果再调整微调配置造成测试泄漏。
"$PYTHON" -m claimmatch predict --model "$MODEL_ID" --revision "$MODEL_REVISION" --input data/splits/test.jsonl --output runs/baseline/test_predictions.jsonl --batch-size "$INFERENCE_BATCH_SIZE" --max-length "$MAX_LENGTH" --symmetric
"$PYTHON" -m claimmatch evaluate --predictions runs/baseline/test_predictions.jsonl --threshold runs/baseline/threshold.json --output runs/baseline/test_metrics.json --freeze
"$PYTHON" -m claimmatch predict --model runs/finetuned/best --input data/splits/test.jsonl --output runs/finetuned/test_predictions.jsonl --batch-size "$INFERENCE_BATCH_SIZE" --max-length "$MAX_LENGTH" --symmetric
"$PYTHON" -m claimmatch evaluate --predictions runs/finetuned/test_predictions.jsonl --threshold runs/finetuned/threshold.json --output runs/finetuned/test_metrics.json --freeze

"$PYTHON" -m claimmatch full-pairs --human "$HUMAN_TREE_JSONL" --generated "$GENERATED_TREE_JSONL" --output outputs/all_candidate_pairs.jsonl
"$PYTHON" -m claimmatch predict --model runs/finetuned/best --input outputs/all_candidate_pairs.jsonl --output outputs/all_probabilities.jsonl --batch-size "$INFERENCE_BATCH_SIZE" --max-length "$MAX_LENGTH" --symmetric
"$PYTHON" -m claimmatch map --predictions outputs/all_probabilities.jsonl --threshold runs/finetuned/threshold.json --output-dir outputs/mapping
"$PYTHON" -m claimmatch manifest --root . --output outputs/reproducibility_manifest.json

echo "Pipeline complete. Review runs/*/test_metrics.json and outputs/mapping/."

