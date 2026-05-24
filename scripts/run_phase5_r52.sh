#!/usr/bin/env bash
# Phase 5 R52: fine-tune Qwen2.5-1.5B-Instruct on R52, then run the
# attention-distillation pipeline for 5 seeds.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

QWEN_TEACHER="$HOME/model_archive/qwen2p5_1p5b_instruct_r52/seed_42"

if [ ! -f "$QWEN_TEACHER/adapter_config.json" ]; then
  echo "=== Fine-tuning Qwen2.5-1.5B on R52 ==="
  python -u experiments/teacher_finetune_qwen.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --dataset R52 \
    --seed 42 \
    --epochs 3 \
    --no_4bit \
    --dtype fp16 \
    --batch_size 8 \
    --grad_accum 4 \
    --max_seq 256 \
    --output_dir "$QWEN_TEACHER"
else
  echo "Qwen R52 teacher already trained; skipping fine-tune."
fi

# Seed 42: extract + train
echo "=== Phase 5 R52 seed 42 (extract + train) ==="
python -u experiments/train_phase1_qwen_R8.py \
  --seed 42 \
  --teacher_path "$QWEN_TEACHER" \
  --experiment_name phase5_qwen1p5b_r52 \
  --config configs/phase5_r52.yaml

# Reuse extracted graphs for the remaining seeds
SEED42_DIR="$PROJECT_ROOT/results/phase5_qwen1p5b_r52/seed_42"
for SEED in 123 456 789 1337; do
  OUT="$PROJECT_ROOT/results/phase5_qwen1p5b_r52/seed_${SEED}"
  mkdir -p "$OUT"
  cp -n "$SEED42_DIR/extracted_graphs.pkl" "$OUT/extracted_graphs.pkl"
  echo "=== Phase 5 R52 seed $SEED ==="
  python -u experiments/train_phase1_qwen_R8.py \
    --seed "$SEED" \
    --teacher_path "$QWEN_TEACHER" \
    --experiment_name phase5_qwen1p5b_r52 \
    --from_cache \
    --config configs/phase5_r52.yaml
done

python - <<'PY'
import json, glob
import numpy as np
seeds = []
for path in sorted(glob.glob("results/phase5_qwen1p5b_r52/seed_*/results.json")):
    with open(path) as f:
        r = json.load(f)
    seeds.append({"seed": r["seed"], "accuracy": r["best_test_accuracy"]})
accs = [s["accuracy"] for s in seeds]
out = {
    "seeds": sorted(seeds, key=lambda s: s["seed"]),
    "mean": float(np.mean(accs)),
    "std": float(np.std(accs, ddof=1)),
    "n_seeds": len(accs),
}
with open("results/phase5_qwen1p5b_r52_5seeds.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPhase 5 R52: mean {out['mean']:.2f}%  std {out['std']:.2f}%")
PY
