#!/usr/bin/env bash
# Phase 4 ablation, DeBERTa arm: full fine-tune DeBERTa-v3-base on R8,
# extract attention, run GraphTM for 5 seeds.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DEBERTA_TEACHER="$HOME/model_archive/deberta_v3_base_r8/seed_42"

if [ ! -d "$DEBERTA_TEACHER" ]; then
  echo "ERROR: DeBERTa teacher not found at $DEBERTA_TEACHER"
  echo "Run scripts/finetune_deberta_r8.sh first."
  exit 1
fi

echo "=== Phase 4 DeBERTa seed 42 (extract + train) ==="
python -u experiments/train_phase1_qwen_R8.py \
  --seed 42 \
  --teacher_model "$DEBERTA_TEACHER" \
  --experiment_name phase4_deberta_r8 \
  --config configs/phase4_causal_vs_bi.yaml

SEED42_DIR="$PROJECT_ROOT/results/phase4_deberta_r8/seed_42"
for SEED in 123 456 789 1337; do
  OUT="$PROJECT_ROOT/results/phase4_deberta_r8/seed_${SEED}"
  mkdir -p "$OUT"
  cp -n "$SEED42_DIR/extracted_graphs.pkl" "$OUT/extracted_graphs.pkl"
  echo "=== Phase 4 DeBERTa seed $SEED ==="
  python -u experiments/train_phase1_qwen_R8.py \
    --seed "$SEED" \
    --teacher_model "$DEBERTA_TEACHER" \
    --experiment_name phase4_deberta_r8 \
    --from_cache \
    --config configs/phase4_causal_vs_bi.yaml
done

python - <<'PY'
import json, glob
import numpy as np
seeds = []
for path in sorted(glob.glob("results/phase4_deberta_r8/seed_*/results.json")):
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
with open("results/phase4_deberta_r8_5seeds.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nDeBERTa arm: mean {out['mean']:.2f}%  std {out['std']:.2f}%")
PY
