#!/usr/bin/env python3
"""Aggregate Phase 4 results across the three teachers.

Reads:
- results/phase1_qwen1p5b_r8_5seeds.json (Qwen, causal)
- results/phase4_bert_r8_5seeds.json (BERT, bidirectional)
- results/phase4_deberta_r8_5seeds.json (DeBERTa, bidirectional)

Writes:
- results/phase4_summary.json with per-teacher summaries, pairwise paired
  Wilcoxon signed-rank tests (Bonferroni-corrected), and graph-topology
  statistics from the cached extracted_graphs.pkl of each teacher.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from eval.stats import paired_wilcoxon, bonferroni_correct
from utils.graph_analysis import summarize_graph_corpus


TEACHERS = [
    ("Qwen2.5-1.5B-Instruct (causal)",
        "results/phase1_qwen1p5b_r8",
        "results/phase1_qwen1p5b_r8/seed_42/extracted_graphs.pkl"),
    ("BERT-base-uncased (bidirectional)",
        "results/phase4_bert_r8",
        "results/phase4_bert_r8/seed_42/extracted_graphs.pkl"),
    ("DeBERTa-v3-base (bidirectional)",
        "results/phase4_deberta_r8",
        "results/phase4_deberta_r8/seed_42/extracted_graphs.pkl"),
]

FAIR_EPOCHS = 30


def load_seeds(path: str) -> list:
    with open(os.path.join(PROJECT_ROOT, path)) as f:
        data = json.load(f)
    return data["seeds"]


def best_within_n_epochs(results_dir: str, n_epochs: int = 30):
    """Recompute each seed's best test accuracy within the first n_epochs.

    Lets us compare runs that were configured with different total epoch
    counts (e.g. seed 42 of Phase 4 BERT ran 60 epochs because the
    original config was still set to 60).
    """
    import glob
    out = []
    for p in sorted(glob.glob(os.path.join(PROJECT_ROOT, results_dir, "seed_*/results.json"))):
        with open(p) as f:
            r = json.load(f)
        history = r.get("history", [])
        if not history:
            continue
        best = max(h["test"] for h in history if h["epoch"] < n_epochs)
        out.append({"seed": r["seed"], "accuracy": best})
    return sorted(out, key=lambda s: s["seed"])


def main():
    per_teacher = {}
    for name, results_dir, cache_path in TEACHERS:
        full_dir = os.path.join(PROJECT_ROOT, results_dir)
        full_cache = os.path.join(PROJECT_ROOT, cache_path)
        if not os.path.isdir(full_dir):
            print(f"  [missing] {results_dir}")
            continue
        # Re-derive best within first FAIR_EPOCHS so comparison is fair
        # regardless of how many total epochs each teacher's runs used.
        seeds = best_within_n_epochs(results_dir, n_epochs=FAIR_EPOCHS)
        if not seeds:
            print(f"  [no seed results yet] {results_dir}")
            continue
        accs = [s["accuracy"] for s in seeds]
        per_teacher[name] = {
            "n_seeds": len(accs),
            "mean": float(np.mean(accs)),
            "std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "median": float(np.median(accs)),
            "seeds": seeds,
        }
        if os.path.exists(full_cache):
            with open(full_cache, "rb") as f:
                cached = pickle.load(f)
            stats = summarize_graph_corpus(
                cached["train_edges"][:1000],
                [len(n) for n in cached["train_nodes"][:1000]],
            )
            per_teacher[name]["graph_stats"] = stats
            print(f"  {name}: stats over first 1000 docs -> {stats}")

    pairs = []
    teacher_names = list(per_teacher.keys())
    for i in range(len(teacher_names)):
        for j in range(i + 1, len(teacher_names)):
            a, b = teacher_names[i], teacher_names[j]
            a_seeds = {s["seed"]: s["accuracy"] for s in per_teacher[a]["seeds"]}
            b_seeds = {s["seed"]: s["accuracy"] for s in per_teacher[b]["seeds"]}
            common = sorted(set(a_seeds) & set(b_seeds))
            if len(common) < 5:
                continue
            a_arr = [a_seeds[s] for s in common]
            b_arr = [b_seeds[s] for s in common]
            test = paired_wilcoxon(a_arr, b_arr, alternative="two-sided")
            pairs.append({"a": a, "b": b, **test, "common_seeds": common})

    if pairs:
        ps = [p["p_value"] for p in pairs]
        for p, pc in zip(pairs, bonferroni_correct(ps)):
            p["p_value_bonferroni"] = pc

    out = {"teachers": per_teacher, "pairwise_wilcoxon": pairs}
    out_path = os.path.join(PROJECT_ROOT, "results/phase4_summary.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}\n")

    print("=== Phase 4: causal vs. bidirectional ===")
    for name, info in per_teacher.items():
        print(f"  {name:45s}  {info['mean']:.2f}% +/- {info['std']:.2f}% (n={info['n_seeds']})")
    print()
    for p in pairs:
        sig = "***" if p["p_value_bonferroni"] < 0.01 else ("**" if p["p_value_bonferroni"] < 0.05 else "ns")
        print(
            f"  {p['a']:30s} vs {p['b']:30s}: "
            f"diff={p['mean_diff']:+.2f} pp, p={p['p_value']:.4f}, "
            f"p_bonf={p['p_value_bonferroni']:.4f} {sig}"
        )


if __name__ == "__main__":
    main()
