#!/usr/bin/env bash
# Phase 5: harder datasets (R52, 20NG, Ohsumed, MR).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

python experiments/scale_phase5_datasets.py \
    --base_config configs/phase5_datasets.yaml \
    --output results/phase5_datasets.json
