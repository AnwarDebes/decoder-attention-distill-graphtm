#!/usr/bin/env python3
"""Phase 1: Train GraphTM on Qwen2.5-1.5B attention-derived graphs.

Loads the LoRA-fine-tuned Qwen teacher, extracts attention edges per
document, builds a GraphTM `Graphs` object, and trains the
MultiClassGraphTsetlinMachine. Records per-epoch accuracy and a
final summary JSON.

Driven by a YAML config (see `configs/phase1_qwen_r8.yaml`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from graphs.builder import build_graphs
from eval.logger import ExperimentLogger
from utils.load_bertgcn_splits import load_split


def resolve_teacher_class(name: str):
    """Lazy import: only pull in torch/transformers when actually needed."""
    name = name.lower()
    if "qwen" in name:
        from teachers.qwen_attention import QwenTeacher
        return QwenTeacher
    if "llama" in name:
        from teachers.llama_attention import LlamaTeacher
        return LlamaTeacher
    if "bert" in name and "deberta" not in name:
        from teachers.bert_attention import BertTeacher
        return BertTeacher
    if "deberta" in name:
        from teachers.deberta_attention import DebertaTeacher
        return DebertaTeacher
    raise ValueError(
        f"Cannot infer teacher class from '{name}'. "
        "Expected qwen/llama/bert/deberta in the name."
    )


def _is_encoder_class(cls) -> bool:
    return cls.__name__ in ("BertTeacher", "DebertaTeacher")


def slugify(s: str) -> str:
    return s.split("/")[-1].lower().replace(".", "p").replace("-", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/phase1_qwen_r8.yaml"
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--teacher_model",
        default=None,
        help="Override cfg.teacher_model. Use the local path for encoder "
             "teachers (BERT, DeBERTa); use the HF base ID for causal LMs.",
    )
    parser.add_argument(
        "--teacher_path",
        default=None,
        help="Override cfg.teacher_path. For LoRA causal teachers this "
             "is the adapter dir; unused for encoders.",
    )
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument(
        "--from_cache",
        action="store_true",
        help="Skip extraction and load extracted graphs from extracted_graphs.pkl in the run dir.",
    )
    args = parser.parse_args()

    cfg_path = args.config
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(PROJECT_ROOT, cfg_path)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.teacher_model is not None:
        cfg["teacher_model"] = args.teacher_model
    if args.teacher_path is not None:
        cfg["teacher_path"] = args.teacher_path
    if args.experiment_name is not None:
        cfg["experiment_name"] = args.experiment_name

    seed = cfg["seed"]
    np.random.seed(seed)

    out_dir = os.path.join(
        PROJECT_ROOT, "results", cfg["experiment_name"], f"seed_{seed}"
    )
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(os.path.join(out_dir, "log.jsonl"))
    logger.log_config(
        {
            "method": "decoder-attention-distill",
            "teacher_model": cfg["teacher_model"],
            "dataset": cfg["dataset"],
            "seed": seed,
            "top_k": cfg["top_k"],
            "clauses": cfg["clauses"],
            "T": cfg["T"],
            "s": cfg["s"],
            "depth": cfg.get("depth", 2),
            "hv_size": cfg.get("hv_size", 1024),
            "hv_bits": cfg.get("hv_bits", 4),
            "max_len": cfg.get("max_len", 128),
            "epochs": cfg["epochs"],
        }
    )

    if cfg.get("teacher_path") is None:
        teacher_dir = os.environ.get(
            "QWEN_TEACHER_DIR", os.path.expanduser("~/model_archive")
        )
        slug = slugify(cfg["teacher_model"])
        cfg["teacher_path"] = os.path.join(
            teacher_dir, f"{slug}_{cfg['dataset'].lower()}", f"seed_{seed}"
        )

    print(f"Teacher model:  {cfg['teacher_model']}")
    print(f"Teacher adapter: {cfg['teacher_path']}")
    print(f"Dataset:        {cfg['dataset']}")
    print(f"Seed:           {seed}")

    print(f"Loading {cfg['dataset']}...")
    split = load_split(cfg["dataset"])
    train_texts = split["train_texts"]
    train_labels = np.asarray(split["train_labels"], dtype=np.uint32)
    test_texts = split["test_texts"]
    test_labels = np.asarray(split["test_labels"], dtype=np.uint32)
    print(
        f"  Train: {len(train_texts)}, Test: {len(test_texts)}, "
        f"Classes: {split['n_classes']}"
    )

    import pickle
    cache_path = os.path.join(out_dir, "extracted_graphs.pkl")
    extract_train_time = 0.0
    extract_test_time = 0.0

    if args.from_cache and os.path.exists(cache_path):
        print(f"Loading cached graphs from {cache_path}...")
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        train_nodes = cached["train_nodes"]
        train_edges = cached["train_edges"]
        test_nodes = cached["test_nodes"]
        test_edges = cached["test_edges"]
        vocab = cached["vocab"]
        layers = cached["layers"]
        print(f"  Loaded {len(train_nodes)} train / {len(test_nodes)} test graphs, vocab={len(vocab)}")
    else:
        TeacherCls = resolve_teacher_class(cfg["teacher_model"])
        is_encoder = _is_encoder_class(TeacherCls)
        teacher_kwargs = dict(num_labels=split["n_classes"])
        if not is_encoder:
            teacher_kwargs["adapter_path"] = cfg["teacher_path"]
            teacher_kwargs["load_in_4bit"] = cfg.get("load_in_4bit", True)
        teacher = TeacherCls.from_pretrained(
            cfg["teacher_model"], **teacher_kwargs
        )
        print(
            f"Teacher layers={teacher.num_layers} "
            f"Q-heads={teacher.num_q_heads} KV-heads={teacher.num_kv_heads}"
        )

        layers = cfg.get("layers")
        if layers is None:
            layers = teacher._default_layers()
        print(f"Layers: {layers}")

        print("Extracting train graphs...")
        t0 = time.time()
        train_nodes, train_edges, vocab = teacher.extract_attention_graphs(
            train_texts,
            top_k=cfg["top_k"],
            layers=layers,
            max_len=cfg.get("max_len", 256),
            batch_size=cfg.get("extract_batch_size", 16),
            vocab_size=cfg.get("vocab_size", 5000),
        )
        extract_train_time = time.time() - t0
        print(f"  {extract_train_time:.1f}s")

        print("Extracting test graphs...")
        t0 = time.time()
        test_nodes, test_edges, _ = teacher.extract_attention_graphs(
            test_texts,
            top_k=cfg["top_k"],
            layers=layers,
            max_len=cfg.get("max_len", 256),
            batch_size=cfg.get("extract_batch_size", 16),
            vocab_size=cfg.get("vocab_size", 5000),
        )
        extract_test_time = time.time() - t0
        print(f"  {extract_test_time:.1f}s")

        with open(cache_path, "wb") as f:
            pickle.dump(
                {
                    "train_nodes": train_nodes,
                    "train_edges": train_edges,
                    "test_nodes": test_nodes,
                    "test_edges": test_edges,
                    "vocab": vocab,
                    "layers": list(layers),
                },
                f,
            )
        print(f"Cached extracted graphs to {cache_path}")

    # Hand the rest of the pipeline (graph build + GraphTM training) to
    # a child process. The GraphTsetlinMachine library uses pycuda, which
    # crashes with "illegal memory access" if torch's CUDA context is
    # also live in the same process (observed on V100). Running it in a
    # fresh interpreter is the simplest fix.
    import subprocess

    # Persist the resolved config alongside the cache so the child
    # process sees the same values (top_k, layers, clauses, etc.).
    resolved_cfg = dict(cfg)
    resolved_cfg["layers"] = list(layers)
    resolved_cfg["seed"] = seed
    resolved_cfg_path = os.path.join(out_dir, "resolved_config.yaml")
    with open(resolved_cfg_path, "w") as f:
        yaml.safe_dump(resolved_cfg, f)

    # Append extraction-time metadata to the log before handing off.
    logger.log_epoch(
        -1,
        {
            "phase": "extraction_done",
            "extract_train_time": extract_train_time,
            "extract_test_time": extract_test_time,
            "n_train": len(train_nodes),
            "n_test": len(test_nodes),
            "vocab_size": len(vocab),
        },
    )
    logger.close()

    cmd = [
        sys.executable,
        os.path.join(PROJECT_ROOT, "experiments", "train_graphtm_only.py"),
        "--config", resolved_cfg_path,
        "--cache_path", cache_path,
        "--out_dir", out_dir,
    ]
    print(f"\nLaunching GraphTM training in subprocess: {' '.join(cmd)}\n")
    rc = subprocess.call(cmd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
