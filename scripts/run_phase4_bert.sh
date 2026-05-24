#!/usr/bin/env bash
# Phase 4 ablation, BERT arm: extract attention from the existing
# bert-base-uncased R8 teacher (paper-b checkpoint, lives outside this
# repo) once, then run GraphTM for 5 seeds reusing the same extraction.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

BERT_TEACHER="$HOME/model_archive/bert_teacher_R8/seed_42"

if [ ! -d "$BERT_TEACHER" ]; then
  echo "ERROR: BERT teacher not found at $BERT_TEACHER"
  exit 1
fi

# Seed 42: extract + train; seeds 123-1337 reuse the cache.
# For encoder teachers, the teacher path *is* the model name; pass it as
# --teacher_model so AutoModelForSequenceClassification.from_pretrained loads
# the local checkpoint (vs. the HF base "bert-base-uncased" which is untrained).
echo "=== Phase 4 BERT seed 42 (extract + train) ==="
python -u experiments/train_phase1_qwen_R8.py \
  --seed 42 \
  --teacher_model "$BERT_TEACHER" \
  --experiment_name phase4_bert_r8 \
  --config configs/phase4_causal_vs_bi.yaml

# Reuse extracted graphs for the remaining seeds
SEED42_DIR="$PROJECT_ROOT/results/phase4_bert_r8/seed_42"
for SEED in 123 456 789 1337; do
  OUT="$PROJECT_ROOT/results/phase4_bert_r8/seed_${SEED}"
  mkdir -p "$OUT"
  cp -n "$SEED42_DIR/extracted_graphs.pkl" "$OUT/extracted_graphs.pkl"
  echo "=== Phase 4 BERT seed $SEED ==="
  python -u experiments/train_phase1_qwen_R8.py \
    --seed "$SEED" \
    --teacher_model "$BERT_TEACHER" \
    --experiment_name phase4_bert_r8 \
    --from_cache \
    --config configs/phase4_causal_vs_bi.yaml
done

# Aggregate
python - <<'PY'
import json, glob
import numpy as np
seeds = []
for path in sorted(glob.glob("results/phase4_bert_r8/seed_*/results.json")):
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
with open("results/phase4_bert_r8_5seeds.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nBERT arm: mean {out['mean']:.2f}%  std {out['std']:.2f}%")
PY
