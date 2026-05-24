#!/usr/bin/env python3
"""Phase 3: Teacher scaling ladder.

Sweeps teacher size (Qwen2.5-1.5B / 3B / 7B / 14B) with the winning
config from Phase 2. Three seeds per teacher to start, scale to five
for the winner. Stops early if two consecutive steps yield less than
0.3 pp gain at the same seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


TEACHER_LADDER = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "1.5b"),
    ("Qwen/Qwen2.5-3B-Instruct", "3b"),
    ("Qwen/Qwen2.5-7B-Instruct", "7b"),
    ("Qwen/Qwen2.5-14B-Instruct", "14b"),
]
SEEDS = [42, 123, 456]
EARLY_STOP_DELTA_PP = 0.3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default="configs/phase1_qwen_r8.yaml")
    parser.add_argument(
        "--output", default="results/phase3_scaling.json"
    )
    parser.add_argument(
        "--no_early_stop",
        action="store_true",
        help="Run the full ladder even if gains saturate.",
    )
    args = parser.parse_args()

    base_path = args.base_config
    if not os.path.isabs(base_path):
        base_path = os.path.join(PROJECT_ROOT, base_path)
    with open(base_path) as f:
        base_cfg = yaml.safe_load(f)

    tmp_cfg = os.path.join(PROJECT_ROOT, "configs", "_tmp_phase3.yaml")
    train_script = os.path.join(
        PROJECT_ROOT, "experiments", "train_phase1_qwen_R8.py"
    )

    results = []
    means = []
    for model_id, tag in TEACHER_LADDER:
        cell_accs = []
        for seed in SEEDS:
            cfg = dict(base_cfg)
            cfg["teacher_model"] = model_id
            cfg["seed"] = seed
            cfg["experiment_name"] = f"phase3_{tag}"
            cfg["teacher_path"] = None  # let trainer resolve from QWEN_TEACHER_DIR
            with open(tmp_cfg, "w") as f:
                yaml.dump(cfg, f)

            print(f"=== teacher={tag} seed={seed} ===")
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
                acc = r["best_test_accuracy"]
                cell_accs.append(acc)
                results.append(
                    {"teacher": tag, "seed": seed, "accuracy": acc}
                )

        if cell_accs:
            cell_mean = sum(cell_accs) / len(cell_accs)
            means.append((tag, cell_mean))
            print(f"  {tag} mean = {cell_mean:.2f}%")

            if not args.no_early_stop and len(means) >= 3:
                delta1 = means[-1][1] - means[-2][1]
                delta2 = means[-2][1] - means[-3][1]
                if delta1 < EARLY_STOP_DELTA_PP and delta2 < EARLY_STOP_DELTA_PP:
                    print(
                        f"  Early stop: two consecutive steps yielded < "
                        f"{EARLY_STOP_DELTA_PP} pp."
                    )
                    break

    out_path = os.path.join(PROJECT_ROOT, args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "per_seed": results,
                "means": [{"teacher": t, "mean": m} for t, m in means],
            },
            f,
            indent=2,
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
