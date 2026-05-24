"""Statistical testing utilities for experiment evaluation.

- Paired Wilcoxon signed-rank test (primary).
- Bonferroni correction for multi-comparison tables.
- Bootstrap confidence intervals.
- Multi-seed aggregation.
"""
from __future__ import annotations

from typing import List

import numpy as np
from scipy import stats


def paired_wilcoxon(scores_a, scores_b, alternative: str = "two-sided") -> dict:
    """Paired Wilcoxon signed-rank test.

    Args:
        scores_a: scores for method A, one per seed.
        scores_b: scores for method B, one per seed (same order).
        alternative: "two-sided", "greater", or "less".

    Returns:
        dict with statistic, p_value, significance flags, mean_diff.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    assert len(a) == len(b) >= 5, (
        f"Need at least 5 paired observations, got {len(a)}"
    )

    stat, p = stats.wilcoxon(a, b, alternative=alternative)
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "significant_005": bool(p < 0.05),
        "significant_001": bool(p < 0.01),
        "n_pairs": len(a),
        "mean_diff": float(np.mean(a - b)),
        "alternative": alternative,
    }


def bonferroni_correct(p_values: List[float]) -> List[float]:
    """Bonferroni correction for a list of p-values."""
    n = len(p_values)
    return [min(p * n, 1.0) for p in p_values]


def bootstrap_ci(
    scores, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42
) -> dict:
    """Bootstrap confidence interval for the mean."""
    rng = np.random.RandomState(seed)
    scores = np.asarray(scores, dtype=float)
    n = len(scores)

    means = []
    for _ in range(n_bootstrap):
        sample = scores[rng.randint(0, n, size=n)]
        means.append(np.mean(sample))
    means = np.asarray(means)

    alpha = (1 - ci) / 2
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(scores)),
        "ci_low": float(np.percentile(means, 100 * alpha)),
        "ci_high": float(np.percentile(means, 100 * (1 - alpha))),
        "ci_level": ci,
        "n_bootstrap": n_bootstrap,
        "n_samples": n,
    }


def summarize_seeds(seed_results: List[dict]) -> dict:
    """Aggregate per-seed result dicts into mean/std/median/min/max."""
    accs: List[float] = []
    for r in seed_results:
        acc = (
            r.get("accuracy")
            or r.get("best_test_accuracy")
            or r.get("test_accuracy")
        )
        if acc is not None:
            accs.append(float(acc))

    if not accs:
        return {"error": "no accuracy values found"}

    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "median": float(np.median(accs)),
        "min": float(np.min(accs)),
        "max": float(np.max(accs)),
        "n_seeds": len(accs),
        "all_seeds": accs,
    }
