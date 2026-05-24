"""Unit tests for the teacher abstract interface.

We test the graph-construction logic in `AttentionTeacher` directly
by mocking out the model forward pass. This avoids loading any real
HuggingFace checkpoint while still exercising the edge-extraction
and special-token handling paths.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


class StubTeacher:
    """Minimal stub implementing the AttentionTeacher abstract API."""

    is_causal = True

    def __init__(self, num_layers=3, q_heads=4, kv_heads=2):
        from teachers.base import AttentionTeacher

        # Compose, not inherit: subclassing ABC needs all abstracts implemented.
        # We compose so the test can drive `extract_attention_graphs` directly.
        self._tch = self._make_concrete(
            AttentionTeacher, num_layers, q_heads, kv_heads
        )

    def _make_concrete(self, AT, n_layers, q, kv):
        class Concrete(AT):
            num_layers = n_layers
            num_q_heads = q
            num_kv_heads = kv
            is_causal = True

            def __init__(self):
                pass

            def extract_attention_batch(self, texts, max_len):
                attns = []
                tokens_per_doc = []
                for t in texts:
                    toks = t.split()
                    n = len(toks)
                    a = np.full((n_layers, n, n), 1.0 / max(n, 1))
                    np.fill_diagonal(a[0], 0)
                    np.fill_diagonal(a[1], 0)
                    np.fill_diagonal(a[2], 0)
                    attns.append(a.astype(np.float32))
                    tokens_per_doc.append(toks)
                return attns, tokens_per_doc

            def _skip_special_tokens(self, tokens):
                return (0, 0)

            def _default_layers(self):
                return [0, 1, 2]

        return Concrete()


def test_graph_construction_via_stub():
    stub = StubTeacher()
    texts = ["the cat sat on the mat", "a dog barked"]
    all_nodes, all_edges, vocab = stub._tch.extract_attention_graphs(
        texts, top_k=2, max_len=32, batch_size=8, vocab_size=10, verbose=False
    )
    assert len(all_nodes) == 2
    assert len(all_edges) == 2
    # First doc has 6 tokens; should yield 6 nodes.
    assert len(all_nodes[0]) == 6
    # Each token gets up to top_k attn edges + 2 sequential per pair.
    n = len(all_nodes[0])
    expected_seq_edges = 2 * (n - 1)
    attn_edges = [e for e in all_edges[0] if e[2] == "attn"]
    seq_edges = [e for e in all_edges[0] if e[2] in ("seq", "seq_inv")]
    assert len(seq_edges) == expected_seq_edges
    assert len(attn_edges) > 0
    # Vocab should include all unique words.
    assert "the" in vocab and "cat" in vocab


def test_default_layers_picks_three():
    from teachers.qwen_attention import QwenTeacher

    class FakeQwen(QwenTeacher):
        num_layers = 28
        num_q_heads = 12
        num_kv_heads = 2

        def __init__(self):
            pass

    fq = FakeQwen()
    layers = fq._default_layers()
    assert len(layers) == 3
    assert all(0 <= l < 28 for l in layers)


def test_default_layers_bert_base():
    from teachers.bert_attention import BertTeacher

    class FakeBert(BertTeacher):
        num_layers = 12
        num_q_heads = 12
        num_kv_heads = 12

        def __init__(self):
            pass

    fb = FakeBert()
    assert fb._default_layers() == [6, 8, 10]
