#!/usr/bin/env bash
# Run Phase 1 GraphTM for the 4 remaining seeds, re-using the seed_42
# Qwen teacher and its extracted_graphs.pkl (extraction is deterministic
# for a fixed teacher; only GraphTM internal RNG changes between seeds).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SEED42_DIR="$PROJECT_ROOT/results/phase1_qwen1p5b_r8/seed_42"
TEACHER="$HOME/model_archive/qwen2p5_1p5b_instruct_r8/seed_42"

for SEED in 123 456 789 1337; do
  OUT="$PROJECT_ROOT/results/phase1_qwen1p5b_r8/seed_${SEED}"
  mkdir -p "$OUT"
  cp -n "$SEED42_DIR/extracted_graphs.pkl" "$OUT/extracted_graphs.pkl"
  echo "=== Phase 1 seed $SEED ==="
  python -u experiments/train_phase1_qwen_R8.py \
    --seed "$SEED" \
    --teacher_path "$TEACHER" \
    --from_cache
done

# Aggregate into a 5-seed summary
python - <<'PY'
import json, glob, os
import numpy as np
seeds = []
for path in sorted(glob.glob("results/phase1_qwen1p5b_r8/seed_*/results.json")):
    with open(path) as f:
        r = json.load(f)
    seeds.append({"seed": r["seed"], "accuracy": r["best_test_accuracy"]})
accs = [s["accuracy"] for s in seeds]
out = {
    "seeds": sorted(seeds, key=lambda s: s["seed"]),
    "mean": float(np.mean(accs)),
    "std": float(np.std(accs, ddof=1)),
    "median": float(np.median(accs)),
    "min": float(np.min(accs)),
    "max": float(np.max(accs)),
    "n_seeds": len(accs),
}
os.makedirs("results", exist_ok=True)
with open("results/phase1_qwen1p5b_r8_5seeds.json", "w") as f:
    json.dump(out, f, indent=2)
print("\n=== Phase 1: 5-seed summary ===")
print(f"Mean: {out['mean']:.2f}%  Std: {out['std']:.2f}%  Median: {out['median']:.2f}%")
for s in out["seeds"]:
    print(f"  seed={s['seed']}: {s['accuracy']:.2f}%")
PY
