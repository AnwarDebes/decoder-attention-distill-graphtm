"""Smoke tests: verify imports, abstract interface, and graph stats.

These do not require GPU or any teacher checkpoint, so they can run
in CI.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def test_eval_logger_imports():
    from eval.logger import ExperimentLogger  # noqa: F401


def test_eval_stats_imports():
    from eval.stats import (  # noqa: F401
        paired_wilcoxon,
        bootstrap_ci,
        summarize_seeds,
        bonferroni_correct,
    )


def test_teacher_interface_imports():
    from teachers.base import AttentionTeacher  # noqa: F401
    from teachers.causal_lm import CausalLMTeacher  # noqa: F401
    from teachers.encoder import EncoderTeacher  # noqa: F401
    from teachers.qwen_attention import QwenTeacher  # noqa: F401
    from teachers.llama_attention import LlamaTeacher  # noqa: F401
    from teachers.bert_attention import BertTeacher  # noqa: F401
    from teachers.deberta_attention import DebertaTeacher  # noqa: F401


def test_graph_analysis():
    from utils.graph_analysis import (
        average_degree,
        edge_symmetry_ratio,
        graph_diameter,
        attention_entropy,
    )

    edges = [
        ("a_0", "b_1", "attn"),
        ("b_1", "a_0", "attn"),
        ("a_0", "b_1", "seq"),
        ("b_1", "a_0", "seq_inv"),
    ]
    in_d, out_d = average_degree(edges)
    assert in_d == 2.0 and out_d == 2.0
    assert edge_symmetry_ratio(edges) == 1.0
    assert graph_diameter(edges) >= 1

    attn = np.array([[0.5, 0.5], [1.0, 0.0]])
    h = attention_entropy(attn)
    assert h > 0


def test_stats_paired_wilcoxon():
    from eval.stats import paired_wilcoxon

    a = [94.5, 94.8, 95.1, 94.6, 94.9]
    b = [93.0, 93.5, 93.2, 93.1, 93.4]
    result = paired_wilcoxon(a, b, alternative="greater")
    assert result["p_value"] < 0.05
    assert result["mean_diff"] > 0


def test_stats_summarize_seeds():
    from eval.stats import summarize_seeds

    seeds = [
        {"seed": 42, "accuracy": 94.5},
        {"seed": 123, "accuracy": 94.8},
        {"seed": 456, "accuracy": 95.1},
        {"seed": 789, "accuracy": 94.6},
        {"seed": 1337, "accuracy": 94.9},
    ]
    summary = summarize_seeds(seeds)
    assert "mean" in summary
    assert abs(summary["mean"] - 94.78) < 0.01
    assert summary["n_seeds"] == 5


def test_bonferroni():
    from eval.stats import bonferroni_correct

    assert bonferroni_correct([0.01, 0.02, 0.5]) == [0.03, 0.06, 1.0]


def test_bootstrap_ci_shape():
    from eval.stats import bootstrap_ci

    result = bootstrap_ci(
        [94.5, 94.8, 95.1, 94.6, 94.9], n_bootstrap=200, seed=0
    )
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]


def test_load_bertgcn_splits_signature():
    from utils.load_bertgcn_splits import load_split, DATASETS

    assert "R8" in DATASETS
    # Don't actually load (data may not be present in CI), just confirm
    # the function exists and the dataset list is right.
    assert callable(load_split)
