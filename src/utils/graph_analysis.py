"""Graph-topology statistics for the Phase 4 ablation.

When we compare attention graphs produced by different teachers
(BERT bidirectional vs. Qwen causal vs. DeBERTa bidirectional), we
want to characterise the topology along several axes:

- Average in/out degree.
- Edge symmetry (fraction of edges with a reverse counterpart).
- Graph diameter (longest shortest path).
- Per-token attention entropy (sanity check for "too diffuse").
"""
from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple

import numpy as np


Edge = Tuple[str, str, str]


def average_degree(edges: List[Edge]) -> Tuple[float, float]:
    """Return (avg_in_degree, avg_out_degree) for a single graph."""
    out_deg = defaultdict(int)
    in_deg = defaultdict(int)
    nodes = set()
    for s, d, _ in edges:
        out_deg[s] += 1
        in_deg[d] += 1
        nodes.add(s)
        nodes.add(d)
    if not nodes:
        return 0.0, 0.0
    n = len(nodes)
    return (sum(in_deg.values()) / n, sum(out_deg.values()) / n)


def edge_symmetry_ratio(edges: List[Edge]) -> float:
    """Fraction of directed edges whose reverse counterpart is also present.

    Sequential edges ("seq", "seq_inv") are inherently symmetric, so
    they are excluded from the calculation. Only "attn" edges are
    considered.
    """
    attn_edges = [(s, d) for s, d, t in edges if t == "attn"]
    if not attn_edges:
        return 0.0
    edge_set = set(attn_edges)
    reciprocal = sum(1 for s, d in attn_edges if (d, s) in edge_set)
    return reciprocal / len(attn_edges)


def graph_diameter(edges: List[Edge], max_nodes: int = 500) -> int:
    """Longest shortest path (in edges) between any two reachable nodes.

    Implemented with repeated BFS. For graphs larger than `max_nodes`
    we return -1 to skip the expensive computation.
    """
    adj = defaultdict(set)
    nodes = set()
    for s, d, _ in edges:
        adj[s].add(d)
        nodes.add(s)
        nodes.add(d)
    if not nodes:
        return 0
    if len(nodes) > max_nodes:
        return -1

    best = 0
    nodes_list = list(nodes)
    for src in nodes_list:
        dist = {src: 0}
        queue = [src]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for nxt in adj[cur]:
                if nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    if dist[nxt] > best:
                        best = dist[nxt]
                    queue.append(nxt)
    return best


def attention_entropy(attn: np.ndarray, eps: float = 1e-12) -> float:
    """Average Shannon entropy of per-row attention distributions.

    `attn` is a (seq, seq) row-stochastic matrix (or close to it).
    Higher entropy = more diffuse attention.
    """
    if attn.size == 0:
        return 0.0
    row_sums = attn.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    p = attn / row_sums
    h = -np.sum(p * np.log(p + eps), axis=1)
    return float(h.mean())


def summarize_graph_corpus(
    all_edges: List[List[Edge]], all_nodes_count: List[int]
) -> dict:
    """Aggregate per-doc topology stats over a corpus."""
    in_degs, out_degs, syms, diams = [], [], [], []
    for edges in all_edges:
        i, o = average_degree(edges)
        in_degs.append(i)
        out_degs.append(o)
        syms.append(edge_symmetry_ratio(edges))
        d = graph_diameter(edges)
        if d >= 0:
            diams.append(d)
    return {
        "avg_in_degree_mean": float(np.mean(in_degs)) if in_degs else 0.0,
        "avg_out_degree_mean": float(np.mean(out_degs)) if out_degs else 0.0,
        "edge_symmetry_mean": float(np.mean(syms)) if syms else 0.0,
        "diameter_mean": float(np.mean(diams)) if diams else 0.0,
        "diameter_max": int(np.max(diams)) if diams else 0,
        "nodes_mean": float(np.mean(all_nodes_count)) if all_nodes_count else 0.0,
        "n_docs": len(all_edges),
    }
