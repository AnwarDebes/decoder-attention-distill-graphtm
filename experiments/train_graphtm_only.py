#!/usr/bin/env python3
"""Train a MultiClassGraphTsetlinMachine on cached attention graphs.

This script intentionally does NOT import torch or transformers. It is
designed to run in a fresh Python process after the extraction step has
saved nodes/edges/vocab to disk. Mixing torch's CUDA state with
pycuda's (which the GraphTsetlinMachine library uses under the hood)
causes illegal-memory-access errors on V100, so the extraction and
training steps must live in separate processes.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from graphs.builder import build_graphs
from eval.logger import ExperimentLogger
from utils.load_bertgcn_splits import load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache_path", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    np.random.seed(seed)

    print(f"Loading cached graphs from {args.cache_path}...")
    with open(args.cache_path, "rb") as f:
        cached = pickle.load(f)
    train_nodes = cached["train_nodes"]
    train_edges = cached["train_edges"]
    test_nodes = cached["test_nodes"]
    test_edges = cached["test_edges"]
    vocab = cached["vocab"]
    layers = cached["layers"]
    print(
        f"  Loaded {len(train_nodes)} train / {len(test_nodes)} test graphs, "
        f"vocab={len(vocab)}, layers={layers}"
    )

    split = load_split(cfg["dataset"])
    train_labels = np.asarray(split["train_labels"], dtype=np.uint32)
    test_labels = np.asarray(split["test_labels"], dtype=np.uint32)

    # Truncate to whichever side is shorter to be safe (extraction may
    # drop pathological docs, but R8 shouldn't see this).
    n_train = min(len(train_nodes), len(train_labels))
    n_test = min(len(test_nodes), len(test_labels))
    train_nodes = train_nodes[:n_train]
    train_edges = train_edges[:n_train]
    test_nodes = test_nodes[:n_test]
    test_edges = test_edges[:n_test]
    train_labels = train_labels[:n_train]
    test_labels = test_labels[:n_test]

    print("Building GraphTM graphs...")
    graphs_train = build_graphs(
        train_nodes,
        train_edges,
        vocab,
        hv_size=cfg.get("hv_size", 1024),
        hv_bits=cfg.get("hv_bits", 4),
    )
    graphs_test = build_graphs(
        test_nodes, test_edges, vocab, init_with=graphs_train
    )

    # Import the TM only after graphs are built so the pycuda context
    # is established once.
    from GraphTsetlinMachine.tm import MultiClassGraphTsetlinMachine

    tm = MultiClassGraphTsetlinMachine(
        cfg["clauses"],
        cfg["T"],
        cfg["s"],
        depth=cfg.get("depth", 2),
        message_size=cfg.get("message_size", 512),
        message_bits=cfg.get("message_bits", 4),
        max_included_literals=cfg.get("max_included_literals", 32),
    )

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "log.jsonl")
    # Append rather than overwrite (extraction phase already wrote a config line).
    if os.path.exists(log_path):
        logger = ExperimentLogger.__new__(ExperimentLogger)
        logger.log_path = log_path
        logger.f = open(log_path, "a")
        logger.start_time = time.time()
    else:
        logger = ExperimentLogger(log_path)

    history = []
    best_acc = 0.0
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        tm.fit(graphs_train, train_labels, epochs=1, incremental=True)
        train_time = time.time() - t0

        preds = tm.predict(graphs_test)
        acc = float(100 * (preds == test_labels).mean())
        if acc > best_acc:
            best_acc = acc
        train_preds = tm.predict(graphs_train)
        train_acc = float(100 * (train_preds == train_labels).mean())

        history.append({"epoch": epoch, "train": train_acc, "test": acc})
        logger.log_epoch(
            epoch,
            {
                "accuracy": acc,
                "train_accuracy": train_acc,
                "best_accuracy": best_acc,
                "train_time": float(train_time),
            },
        )

        if epoch % 2 == 0 or epoch == cfg["epochs"] - 1:
            print(
                f"  E{epoch:3d}: test={acc:.2f}% train={train_acc:.2f}% "
                f"best={best_acc:.2f}% time={train_time:.1f}s",
                flush=True,
            )

    summary = {
        "experiment": cfg["experiment_name"],
        "method": "decoder-attention-distill",
        "teacher_model": cfg["teacher_model"],
        "dataset": cfg["dataset"],
        "seed": seed,
        "best_test_accuracy": float(best_acc),
        "final_train_accuracy": float(history[-1]["train"]) if history else 0.0,
        "history": history,
        "config": cfg,
    }
    logger.log_summary(summary)
    logger.close()

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Best test accuracy: {best_acc:.2f}% ===")
    print(f"Saved: {args.out_dir}/results.json")


if __name__ == "__main__":
    main()
