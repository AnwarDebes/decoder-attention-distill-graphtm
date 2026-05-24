"""Convert per-document (nodes, edges) into a GraphTM `Graphs` object.

The teacher emits per-document nodes (list of (name, symbol)) and
edges (list of (src, dst, edge_type)). This builder filters them
against a fixed vocabulary, then constructs the Tsetlin Machine
`Graphs` data structure expected by `MultiClassGraphTsetlinMachine`.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Optional, Tuple

from GraphTsetlinMachine.graphs import Graphs


Node = Tuple[str, str]
Edge = Tuple[str, str, str]


def build_graphs(
    doc_nodes: List[List[Node]],
    doc_edges: List[List[Edge]],
    vocab: List[str],
    hv_size: int = 1024,
    hv_bits: int = 4,
    init_with: Optional[Graphs] = None,
) -> Graphs:
    """Build a GraphTM Graphs object.

    Args:
        doc_nodes: per-document list of (node_name, symbol) pairs.
        doc_edges: per-document list of (src_name, dst_name, edge_type).
        vocab: fixed vocabulary of symbols to keep.
        hv_size: hypervector size.
        hv_bits: hypervector bits.
        init_with: an existing Graphs (typically the training Graphs)
            to share symbol encoding with. Required for the test set.

    Returns:
        A `Graphs` object ready to feed into the GraphTM trainer.
    """
    num_graphs = len(doc_nodes)
    vocab_set = set(vocab)

    filtered_nodes: List[List[Node]] = []
    filtered_edges: List[List[Edge]] = []
    for did in range(num_graphs):
        valid_names = set()
        fnodes: List[Node] = []
        for name, symbol in doc_nodes[did]:
            if symbol in vocab_set:
                fnodes.append((name, symbol))
                valid_names.add(name)
        if not fnodes:
            # Pathological case: ensure at least one node so the graph
            # encoder does not crash.
            fnodes = [(f"{vocab[0]}_0", vocab[0])]
            valid_names = {fnodes[0][0]}
        fedges = [
            (s, d, e)
            for s, d, e in doc_edges[did]
            if s in valid_names and d in valid_names
        ]
        filtered_nodes.append(fnodes)
        filtered_edges.append(fedges)

    if init_with is not None:
        graphs = Graphs(num_graphs, init_with=init_with)
    else:
        graphs = Graphs(
            num_graphs,
            symbols=list(vocab),
            hypervector_size=hv_size,
            hypervector_bits=hv_bits,
        )

    for did in range(num_graphs):
        graphs.set_number_of_graph_nodes(did, len(filtered_nodes[did]))
    graphs.prepare_node_configuration()

    for did in range(num_graphs):
        edge_count: Counter = Counter()
        for s, d, e in filtered_edges[did]:
            edge_count[s] += 1
        for name, _symbol in filtered_nodes[did]:
            graphs.add_graph_node(did, name, edge_count.get(name, 0))
    graphs.prepare_edge_configuration()

    for did in range(num_graphs):
        for s, d, e in filtered_edges[did]:
            graphs.add_graph_node_edge(did, s, d, e)

    for did in range(num_graphs):
        for name, symbol in filtered_nodes[did]:
            graphs.add_graph_node_property(did, name, symbol)

    graphs.encode()
    return graphs
