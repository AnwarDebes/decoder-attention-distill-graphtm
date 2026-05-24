#!/usr/bin/env bash
# Phase 2: layer-selection sweep.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

python experiments/sweep_phase2_layers.py \
    --base_config configs/phase1_qwen_r8.yaml \
    --output results/phase2_layer_sweep.json \
    --num_layers_for_all 28
