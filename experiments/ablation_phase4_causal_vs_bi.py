#!/usr/bin/env python3
"""Phase 4: Causal vs. bidirectional attention as a structural prior.

Same dataset (R8 by default), same student hyperparameters, three
teachers:

- bert-base-uncased       (bidirectional baseline).
- Qwen/Qwen2.5-1.5B-Instruct (causal).
- microsoft/deberta-v3-base (modern bidirectional control).

Runs 5 seeds per teacher, computes attention-graph statistics
(degree, edge symmetry, diameter, entropy), and reports paired
Wilcoxon tests comparing the three teachers' downstream accuracy.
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

from eval.stats import paired_wilcoxon, bonferroni_correct, summarize_seeds


TEACHERS = [
    ("bert-base-uncased", "bert"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qwen1p5b"),
    ("microsoft/deberta-v3-base", "deberta"),
]
SEEDS = [42, 123, 456, 789, 1337]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default="configs/phase1_qwen_r8.yaml")
    parser.add_argument(
        "--output", default="results/phase4_causal_vs_bi.json"
    )
    args = parser.parse_args()

    base_path = args.base_config
    if not os.path.isabs(base_path):
        base_path = os.path.join(PROJECT_ROOT, base_path)
    with open(base_path) as f:
        base_cfg = yaml.safe_load(f)

    tmp_cfg = os.path.join(PROJECT_ROOT, "configs", "_tmp_phase4.yaml")
    train_script = os.path.join(
        PROJECT_ROOT, "experiments", "train_phase1_qwen_R8.py"
    )

    per_teacher = {}
    for model_id, tag in TEACHERS:
        seed_accs = []
        for seed in SEEDS:
            cfg = dict(base_cfg)
            cfg["teacher_model"] = model_id
            cfg["seed"] = seed
            cfg["experiment_name"] = f"phase4_{tag}"
            cfg["teacher_path"] = None
            cfg["layers"] = None  # use teacher default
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
                seed_accs.append(
                    {"seed": seed, "accuracy": r["best_test_accuracy"]}
                )

        per_teacher[tag] = {
            "model_id": model_id,
            "seed_results": seed_accs,
            "summary": summarize_seeds(seed_accs),
        }

    tags = [t for _, t in TEACHERS if t in per_teacher]
    pairs = []
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a_tag = tags[i]
            b_tag = tags[j]
            a_seeds = {
                r["seed"]: r["accuracy"]
                for r in per_teacher[a_tag]["seed_results"]
            }
            b_seeds = {
                r["seed"]: r["accuracy"]
                for r in per_teacher[b_tag]["seed_results"]
            }
            common = sorted(set(a_seeds) & set(b_seeds))
            if len(common) < 5:
                continue
            a_arr = [a_seeds[s] for s in common]
            b_arr = [b_seeds[s] for s in common]
            test = paired_wilcoxon(a_arr, b_arr, alternative="two-sided")
            pairs.append({"a": a_tag, "b": b_tag, **test})

    if pairs:
        ps = [t["p_value"] for t in pairs]
        corrected = bonferroni_correct(ps)
        for t, pc in zip(pairs, corrected):
            t["p_value_bonferroni"] = pc

    out = {
        "teachers": per_teacher,
        "pairwise_wilcoxon": pairs,
    }
    out_path = os.path.join(PROJECT_ROOT, args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
