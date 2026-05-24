#!/usr/bin/env bash
# Phase 2 reduced layer sweep: 3 layer bands (early / midlate / late) x
# top_k=5, 3 seeds each = 9 runs. Reuses the Qwen R8 teacher and the
# train-extraction cache for speed (each "extraction" is just running
# the SAME teacher against the SAME 7674 docs but picking different
# layers; we can't naively share the extracted_graphs.pkl across layer
# bands, so each band re-extracts).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

QWEN_TEACHER="$HOME/model_archive/qwen2p5_1p5b_instruct_r8/seed_42"

declare -A LAYERS
LAYERS["early"]="[2, 6, 10]"
LAYERS["midlate"]="[14, 18, 22]"
LAYERS["late"]="[22, 25, 27]"

for BAND in early midlate late; do
  LAYER_LIST="${LAYERS[$BAND]}"

  # Build a per-band config from phase1 base
  CFG_PATH="configs/_phase2_${BAND}.yaml"
  python - "$LAYER_LIST" "$BAND" "$CFG_PATH" <<'PY'
import sys, yaml, os
layer_list = eval(sys.argv[1])
band = sys.argv[2]
out = sys.argv[3]
with open("configs/phase1_qwen_r8.yaml") as f:
    cfg = yaml.safe_load(f)
cfg["experiment_name"] = f"phase2_{band}"
cfg["layers"] = layer_list
with open(out, "w") as f:
    yaml.safe_dump(cfg, f)
PY

  echo "=== Phase 2 band=$BAND seed=42 (extract + train) ==="
  python -u experiments/train_phase1_qwen_R8.py \
    --seed 42 \
    --teacher_path "$QWEN_TEACHER" \
    --config "$CFG_PATH"

  BASE_DIR="$PROJECT_ROOT/results/phase2_${BAND}/seed_42"
  for SEED in 123 456; do
    OUT="$PROJECT_ROOT/results/phase2_${BAND}/seed_${SEED}"
    mkdir -p "$OUT"
    cp -n "$BASE_DIR/extracted_graphs.pkl" "$OUT/extracted_graphs.pkl"
    echo "=== Phase 2 band=$BAND seed=$SEED ==="
    python -u experiments/train_phase1_qwen_R8.py \
      --seed "$SEED" \
      --teacher_path "$QWEN_TEACHER" \
      --config "$CFG_PATH" \
      --from_cache
  done
done

python - <<'PY'
import json, glob, os
import numpy as np
out = {}
for band in ["early", "midlate", "late"]:
    seeds = []
    for path in sorted(glob.glob(f"results/phase2_{band}/seed_*/results.json")):
        with open(path) as f:
            r = json.load(f)
        seeds.append({"seed": r["seed"], "accuracy": r["best_test_accuracy"]})
    accs = [s["accuracy"] for s in seeds]
    out[band] = {
        "seeds": sorted(seeds, key=lambda s: s["seed"]),
        "mean": float(np.mean(accs)) if accs else 0.0,
        "std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "n_seeds": len(accs),
    }
with open("results/phase2_layer_sweep.json", "w") as f:
    json.dump(out, f, indent=2)
print("\n=== Phase 2 layer sweep ===")
for band, info in out.items():
    print(f"  {band:8s}: {info['mean']:.2f}% +/- {info['std']:.2f}% (n={info['n_seeds']})")
PY
