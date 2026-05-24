#!/usr/bin/env bash
# Phase 1: 5-seed reproduction of the Qwen2.5-1.5B baseline.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SEEDS=(42 123 456 789 1337)
for s in "${SEEDS[@]}"; do
  echo "=== Phase 1, seed $s ==="
  python experiments/train_phase1_qwen_R8.py --seed "$s"
done

echo "All seeds complete. Aggregating..."
python - <<'PY'
import json, os, glob
seeds = []
for p in sorted(glob.glob("results/phase1_qwen1p5b_r8/seed_*/results.json")):
    with open(p) as f:
        r = json.load(f)
    seeds.append({"seed": r["seed"], "accuracy": r["best_test_accuracy"]})
import numpy as np
accs = [s["accuracy"] for s in seeds]
out = {"seeds": seeds,
       "mean": float(np.mean(accs)),
       "std": float(np.std(accs, ddof=1))}
with open("results/phase1_qwen1p5b_r8_5seeds.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"Mean: {out['mean']:.2f}%  Std: {out['std']:.2f}%")
PY
