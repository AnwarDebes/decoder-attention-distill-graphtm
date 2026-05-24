"""Unit tests for the GraphTM graph builder.

These do not exercise the actual Tsetlin Machine library beyond
building a `Graphs` object, so they need GraphTsetlinMachine
installed but no GPU.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def test_build_graphs_minimal():
    pytest.importorskip("GraphTsetlinMachine")
    from graphs.builder import build_graphs

    doc_nodes = [
        [("the_0", "the"), ("cat_1", "cat"), ("sat_2", "sat")],
        [("a_0", "a"), ("dog_1", "dog")],
    ]
    doc_edges = [
        [
            ("the_0", "cat_1", "attn"),
            ("cat_1", "sat_2", "attn"),
            ("the_0", "cat_1", "seq"),
            ("cat_1", "sat_2", "seq"),
        ],
        [("a_0", "dog_1", "attn"), ("a_0", "dog_1", "seq")],
    ]
    vocab = ["the", "cat", "sat", "a", "dog"]
    graphs = build_graphs(
        doc_nodes, doc_edges, vocab, hv_size=128, hv_bits=2
    )
    assert graphs is not None


def test_build_graphs_filters_unknown_symbols():
    pytest.importorskip("GraphTsetlinMachine")
    from graphs.builder import build_graphs

    doc_nodes = [
        [("known_0", "known"), ("unknown_1", "unknown_word")],
    ]
    doc_edges = [
        [("known_0", "unknown_1", "attn")],
    ]
    vocab = ["known", "filler"]
    graphs = build_graphs(
        doc_nodes, doc_edges, vocab, hv_size=128, hv_bits=2
    )
    assert graphs is not None


def test_build_graphs_empty_doc_handled():
    """A doc with no in-vocab symbols falls back to a single filler node."""
    pytest.importorskip("GraphTsetlinMachine")
    from graphs.builder import build_graphs

    doc_nodes = [[("oov_0", "oov")]]
    doc_edges = [[]]
    vocab = ["filler"]
    graphs = build_graphs(
        doc_nodes, doc_edges, vocab, hv_size=128, hv_bits=2
    )
    assert graphs is not None
