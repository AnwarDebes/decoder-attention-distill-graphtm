#!/usr/bin/env bash
# Phase 3: teacher scaling ladder.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

python experiments/sweep_phase3_scaling.py \
    --base_config configs/phase1_qwen_r8.yaml \
    --output results/phase3_scaling.json
