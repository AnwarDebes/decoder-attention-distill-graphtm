"""Experiment logging: JSONL per-epoch metrics with hardware/config metadata."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from typing import Optional


def get_hardware_info():
    gpu_name = ""
    cuda_version = ""
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        cuda_version = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        pass

    return {
        "gpu": gpu_name,
        "driver_version": cuda_version,
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


def get_git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=5
        ).strip()
    except Exception:
        return "unknown"


def hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class ExperimentLogger:
    """JSONL logger for experiment runs."""

    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self.log_path = log_path
        self.f = open(log_path, "w")
        self.start_time = time.time()

    def _write(self, entry):
        entry["timestamp"] = time.time()
        self.f.write(json.dumps(entry) + "\n")
        self.f.flush()

    def log_config(self, config: dict, dataset_hashes: Optional[dict] = None):
        self._write(
            {
                "type": "config",
                "config": config,
                "hardware": get_hardware_info(),
                "git_hash": get_git_hash(),
                "dataset_hashes": dataset_hashes or {},
            }
        )

    def log_epoch(self, epoch: int, metrics: dict):
        self._write({"type": "epoch", "epoch": epoch, **metrics})

    def log_summary(self, summary: dict):
        summary["total_time"] = time.time() - self.start_time
        self._write({"type": "summary", **summary})

    def close(self):
        self.f.close()
