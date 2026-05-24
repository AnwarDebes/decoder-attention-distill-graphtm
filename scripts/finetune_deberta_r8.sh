#!/usr/bin/env bash
# Full fine-tune of DeBERTa-v3-base on R8 (5 epochs, lr 2e-5, batch 16, fp16).
# DeBERTa-v3-base is ~184M params, small enough for V100 32GB.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

OUT="$HOME/model_archive/deberta_v3_base_r8/seed_42"
if [ -d "$OUT" ] && [ -f "$OUT/model.safetensors" ]; then
  echo "DeBERTa teacher already fine-tuned at $OUT, skipping."
  exit 0
fi

python -u experiments/teacher_finetune_qwen.py \
  --model microsoft/deberta-v3-base \
  --dataset R8 \
  --seed 42 \
  --bidirectional \
  --epochs 5 \
  --batch_size 16 \
  --lr 2e-5 \
  --max_seq 256 \
  --grad_accum 1 \
  --no_4bit \
  --dtype fp16 \
  --output_dir "$OUT"
