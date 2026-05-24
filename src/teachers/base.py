"""Abstract attention-teacher interface.

A teacher exposes one operation to the rest of the system:
`extract_attention_graphs(texts, top_k, layers, ...)` returning
per-document nodes, per-document edges, and a vocabulary. The
GraphTM builder downstream consumes that triple and is teacher-
agnostic.

Concrete subclasses implement `extract_attention_batch(texts,
max_len)` which returns per-document attention matrices (averaged
over heads) and token strings.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Optional, Tuple

import numpy as np


Node = Tuple[str, str]
Edge = Tuple[str, str, str]


class AttentionTeacher(ABC):
    """Family-agnostic interface for attention extraction."""

    @property
    @abstractmethod
    def num_layers(self) -> int: ...

    @property
    @abstractmethod
    def num_q_heads(self) -> int: ...

    @property
    @abstractmethod
    def num_kv_heads(self) -> int: ...

    @property
    @abstractmethod
    def is_causal(self) -> bool: ...

    @abstractmethod
    def extract_attention_batch(
        self, texts: List[str], max_len: int
    ) -> Tuple[List[np.ndarray], List[List[str]]]:
        """Run the teacher on a batch.

        Returns:
            attns_per_doc: list of (num_layers, seq, seq) ndarrays,
                already averaged across heads. seq may differ per doc.
            tokens_per_doc: list of token-string lists (length seq).
        """
        ...

    def _default_layers(self) -> List[int]:
        """Default to layers at ~50%, ~65%, ~80% of the stack."""
        L = self.num_layers
        return sorted({int(L * 0.50), int(L * 0.65), int(L * 0.80)})

    def _skip_special_tokens(self, tokens: List[str]) -> Tuple[int, int]:
        """How many tokens to skip from each end (e.g., CLS/SEP, BOS/EOS)."""
        return (1, 1) if len(tokens) >= 3 else (0, 0)

    def extract_attention_graphs(
        self,
        texts: List[str],
        top_k: int = 5,
        layers: Optional[List[int]] = None,
        max_len: int = 128,
        batch_size: int = 16,
        vocab_size: int = 5000,
        verbose: bool = True,
    ) -> Tuple[List[List[Node]], List[List[Edge]], List[str]]:
        """Iterate the corpus and produce attention-derived graphs.

        Returns:
            all_nodes: list[list[(node_name, symbol)]] per document.
            all_edges: list[list[(src_name, dst_name, edge_type)]] per
                document. edge_type is "attn", "seq", or "seq_inv".
            vocab: top-N most common tokens across the corpus.
        """
        if layers is None:
            layers = self._default_layers()

        all_nodes: List[List[Node]] = []
        all_edges: List[List[Edge]] = []
        token_counts: Counter = Counter()

        n = len(texts)
        for i in range(0, n, batch_size):
            batch = texts[i : i + batch_size]
            attns_per_doc, tokens_per_doc = self.extract_attention_batch(
                batch, max_len
            )
            for attn, tokens in zip(attns_per_doc, tokens_per_doc):
                # attn: (num_layers, seq, seq); pick the requested layers
                # and average them, then build the graph.
                picked = [l for l in layers if l < attn.shape[0]]
                if not picked:
                    continue
                avg_attn = attn[picked].mean(axis=0)
                nodes, edges = self._build_graph_for_doc(
                    tokens, avg_attn, top_k
                )
                all_nodes.append(nodes)
                all_edges.append(edges)
                for _, symbol in nodes:
                    token_counts[symbol] += 1

            if verbose and (i // batch_size) % 50 == 0:
                done = min(i + batch_size, n)
                print(f"  Extracted {done}/{n} attention graphs")

        vocab = [tok for tok, _ in token_counts.most_common(vocab_size)]
        return all_nodes, all_edges, vocab

    def _build_graph_for_doc(
        self, tokens: List[str], avg_attn: np.ndarray, top_k: int
    ) -> Tuple[List[Node], List[Edge]]:
        """Convert (tokens, attention matrix) to nodes + edges."""
        skip_start, skip_end = self._skip_special_tokens(tokens)
        n_tokens = len(tokens)

        nodes: List[Node] = []
        token_to_idx: dict = {}
        for t_idx in range(skip_start, n_tokens - skip_end):
            tok = tokens[t_idx]
            node_name = f"{tok}_{len(nodes)}"
            nodes.append((node_name, tok))
            token_to_idx[t_idx] = len(nodes) - 1

        if not nodes:
            return [("EMPTY_0", "[EMPTY]")], []

        edges: List[Edge] = []
        for src_orig in range(skip_start, n_tokens - skip_end):
            if src_orig not in token_to_idx:
                continue
            src_idx = token_to_idx[src_orig]

            if src_orig >= avg_attn.shape[0]:
                continue
            weights = avg_attn[src_orig].copy()
            weights[src_orig] = 0.0
            for skip in range(skip_start):
                if skip < weights.shape[0]:
                    weights[skip] = 0.0
            for skip in range(n_tokens - skip_end, n_tokens):
                if skip < weights.shape[0]:
                    weights[skip] = 0.0

            top_indices = np.argsort(weights)[::-1][:top_k]
            for dst_orig in top_indices:
                dst_orig = int(dst_orig)
                if dst_orig in token_to_idx and weights[dst_orig] > 0:
                    dst_idx = token_to_idx[dst_orig]
                    edges.append(
                        (nodes[src_idx][0], nodes[dst_idx][0], "attn")
                    )

        for j in range(len(nodes) - 1):
            edges.append((nodes[j][0], nodes[j + 1][0], "seq"))
            edges.append((nodes[j + 1][0], nodes[j][0], "seq_inv"))

        return nodes, edges
