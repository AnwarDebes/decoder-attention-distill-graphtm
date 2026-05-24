#!/usr/bin/env python3
"""Phase 2: Layer-selection sweep.

Sweeps `layers` x `top_k`, 3 seeds per cell to control cost. Runs
the Phase 1 training script as a subprocess so each cell is isolated
(important because the GraphTM C-extension does not release GPU/CPU
state cleanly between runs in the same process).

Writes a final `results/phase2_layer_sweep.json` with per-cell
mean and per-seed accuracies, plus the winning configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


LAYER_SETS = {
    "early":   [6, 10, 14],
    "mid":     [10, 14, 18],
    "midlate": [14, 18, 22],
    "late":    [18, 22, 26],
    # "all" is filled at runtime from the teacher's num_layers.
}
TOP_KS = [3, 5, 8, 12]
SEEDS = [42, 123, 456]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default="configs/phase1_qwen_r8.yaml")
    parser.add_argument(
        "--output", default="results/phase2_layer_sweep.json"
    )
    parser.add_argument(
        "--num_layers_for_all",
        type=int,
        default=28,
        help="num_hidden_layers of the teacher (for the 'all' cell).",
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    base_path = args.base_config
    if not os.path.isabs(base_path):
        base_path = os.path.join(PROJECT_ROOT, base_path)
    with open(base_path) as f:
        base_cfg = yaml.safe_load(f)

    layer_sets = dict(LAYER_SETS)
    layer_sets["all"] = list(range(args.num_layers_for_all))

    tmp_cfg = os.path.join(PROJECT_ROOT, "configs", "_tmp_phase2.yaml")
    train_script = os.path.join(
        PROJECT_ROOT, "experiments", "train_phase1_qwen_R8.py"
    )

    results = []
    for layer_name, layers in layer_sets.items():
        for top_k in TOP_KS:
            for seed in SEEDS:
                cfg = dict(base_cfg)
                cfg["seed"] = seed
                cfg["top_k"] = top_k
                cfg["layers"] = layers
                cfg["experiment_name"] = (
                    f"phase2_{layer_name}_k{top_k}"
                )

                with open(tmp_cfg, "w") as f:
                    yaml.dump(cfg, f)

                print(
                    f"=== {layer_name} top_k={top_k} seed={seed} ==="
                )
                if args.dry_run:
                    continue
                proc = subprocess.run(
                    [sys.executable, train_script, "--config", tmp_cfg],
                    capture_output=False,
                )
                if proc.returncode != 0:
                    print("  FAILED")
                    continue

                rj = os.path.join(
                    PROJECT_ROOT,
                    "results",
                    cfg["experiment_name"],
                    f"seed_{seed}",
                    "results.json",
                )
                if os.path.exists(rj):
                    with open(rj) as f:
                        r = json.load(f)
                    results.append(
                        {
                            "layers": layer_name,
                            "top_k": top_k,
                            "seed": seed,
                            "accuracy": r["best_test_accuracy"],
                        }
                    )

    summary = {}
    for layer_name in layer_sets:
        for top_k in TOP_KS:
            cell = [
                r
                for r in results
                if r["layers"] == layer_name and r["top_k"] == top_k
            ]
            if cell:
                accs = [r["accuracy"] for r in cell]
                summary[f"{layer_name}_k{top_k}"] = {
                    "mean": float(sum(accs) / len(accs)),
                    "n_seeds": len(accs),
                    "all": accs,
                }

    out_path = os.path.join(PROJECT_ROOT, args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"per_seed": results, "summary": summary}, f, indent=2)
    print(f"Wrote {out_path}")

    if summary:
        best = max(summary.items(), key=lambda kv: kv[1]["mean"])
        print(f"Winner: {best[0]} = {best[1]['mean']:.2f}%")


if __name__ == "__main__":
    main()
