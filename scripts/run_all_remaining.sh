#!/usr/bin/env bash
# Master orchestrator: runs Phase 4 BERT -> DeBERTa fine-tune -> Phase 4
# DeBERTa -> aggregate -> Phase 5 R52 -> Phase 2 sweep.
#
# Assumes Phase 1 (5 seeds) and the Qwen R8 teacher have already
# completed.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export BERTGCN_DATA_DIR=${BERTGCN_DATA_DIR:-$HOME/data_archive/bertgcn_splits}
export QWEN_TEACHER_DIR=${QWEN_TEACHER_DIR:-$HOME/model_archive}
export PYTHONUNBUFFERED=1

echo "############################################"
echo "# Phase 4 BERT arm (uses paper-b's R8 BERT) "
echo "############################################"
bash scripts/run_phase4_bert.sh 2>&1 | tee /tmp/phase4_bert.log

echo "############################################"
echo "# DeBERTa-v3-base full fine-tune on R8     "
echo "############################################"
bash scripts/finetune_deberta_r8.sh 2>&1 | tee /tmp/deberta_finetune.log

echo "############################################"
echo "# Phase 4 DeBERTa arm                      "
echo "############################################"
bash scripts/run_phase4_deberta.sh 2>&1 | tee /tmp/phase4_deberta.log

echo "############################################"
echo "# Aggregate Phase 4 (3-teacher comparison) "
echo "############################################"
python scripts/aggregate_phase4.py 2>&1 | tee /tmp/phase4_summary.log

echo "############################################"
echo "# Phase 5 R52 (Qwen teacher)               "
echo "############################################"
bash scripts/run_phase5_r52.sh 2>&1 | tee /tmp/phase5_r52.log || echo "(Phase 5 had an issue; continuing)"

echo "############################################"
echo "# Phase 2 reduced layer sweep              "
echo "############################################"
bash scripts/run_phase2_reduced.sh 2>&1 | tee /tmp/phase2.log || echo "(Phase 2 had an issue; continuing)"

echo "############################################"
echo "# Done                                     "
echo "############################################"
