#!/usr/bin/env bash
# Fine-tune every teacher used across phases. ~5 to 30 GPU-hours
# depending on the largest models you include.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SEED=42
DATASET=R8

# Causal LMs (LoRA + QLoRA)
for MODEL in \
    Qwen/Qwen2.5-1.5B-Instruct \
    Qwen/Qwen2.5-3B-Instruct \
    Qwen/Qwen2.5-7B-Instruct \
    meta-llama/Llama-3.2-1B-Instruct \
    meta-llama/Llama-3.2-3B-Instruct
do
  echo "=== LoRA fine-tune $MODEL on $DATASET ==="
  python experiments/teacher_finetune_qwen.py \
      --model "$MODEL" --dataset "$DATASET" --seed "$SEED"
done

# Bidirectional controls (full fine-tune)
for MODEL in microsoft/deberta-v3-base
do
  echo "=== Full fine-tune $MODEL on $DATASET ==="
  python experiments/teacher_finetune_qwen.py \
      --model "$MODEL" --dataset "$DATASET" --seed "$SEED" \
      --bidirectional --epochs 5 --batch_size 16 --lr 2e-5 --no_4bit
done

echo "All teachers ready under \$QWEN_TEACHER_DIR."
