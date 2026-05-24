#!/usr/bin/env python3
"""Phase 5: Take the Phase 1 winner and run on R52, 20NG, Ohsumed, IMDb.

For each dataset, 5 seeds, then a final aggregated comparison table
versus the bidirectional baseline (BERT).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from eval.stats import summarize_seeds


DATASETS = ["R52", "20ng", "ohsumed", "mr"]
MAX_LEN_PER_DATASET = {
    "R8": 256,
    "R52": 256,
    "20ng": 512,
    "ohsumed": 512,
    "mr": 128,
}
SEEDS = [42, 123, 456, 789, 1337]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default="configs/phase1_qwen_r8.yaml")
    parser.add_argument(
        "--output", default="results/phase5_datasets.json"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        help="Dataset names to run, defaults to all four.",
    )
    args = parser.parse_args()

    base_path = args.base_config
    if not os.path.isabs(base_path):
        base_path = os.path.join(PROJECT_ROOT, base_path)
    with open(base_path) as f:
        base_cfg = yaml.safe_load(f)

    tmp_cfg = os.path.join(PROJECT_ROOT, "configs", "_tmp_phase5.yaml")
    train_script = os.path.join(
        PROJECT_ROOT, "experiments", "train_phase1_qwen_R8.py"
    )

    per_dataset = {}
    for ds in args.datasets:
        seed_results = []
        for seed in SEEDS:
            cfg = dict(base_cfg)
            cfg["dataset"] = ds
            cfg["seed"] = seed
            cfg["max_len"] = MAX_LEN_PER_DATASET.get(ds, 256)
            cfg["experiment_name"] = f"phase5_{ds.lower()}"
            cfg["teacher_path"] = None
            with open(tmp_cfg, "w") as f:
                yaml.dump(cfg, f)

            print(f"=== dataset={ds} seed={seed} ===")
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
                seed_results.append(
                    {"seed": seed, "accuracy": r["best_test_accuracy"]}
                )

        per_dataset[ds] = {
            "seed_results": seed_results,
            "summary": summarize_seeds(seed_results),
        }

    out_path = os.path.join(PROJECT_ROOT, args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"datasets": per_dataset}, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
