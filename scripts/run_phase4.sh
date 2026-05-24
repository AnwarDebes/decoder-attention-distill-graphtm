#!/usr/bin/env bash
# Phase 4: causal vs. bidirectional ablation.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

python experiments/ablation_phase4_causal_vs_bi.py \
    --base_config configs/phase4_causal_vs_bi.yaml \
    --output results/phase4_causal_vs_bi.json
