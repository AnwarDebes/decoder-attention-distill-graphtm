# Decoder-Attention-Distilled Graph Tsetlin Machine

A Graph Tsetlin Machine that inherits a decoder-only LM's attention
edges as its graph topology. After extraction the teacher is
discarded and the student learns pure Boolean clauses. With a
LoRA-fine-tuned Qwen2.5-1.5B-Instruct teacher, the student reaches
94.53 % +/- 0.26 on R8 across 5 seeds, within 0.24 pp of the BERT
control (94.30 % +/- 0.42) under identical student hyperparameters.

> University of Agder (UiA). Work in progress.

## Project status

Honest disclosure of what has been executed versus what is
specified in the original research plan
([docs/research_plan.md](docs/research_plan.md)).

| Phase | Plan | Status | Notes |
|---|---|---|---|
| 1 | Qwen2.5-1.5B on R8, 5 seeds | done, 5 seeds | 94.53 % +/- 0.26 |
| 2 | 5 layer bands x 4 top-k x 3 seeds | partial: 3 layer bands x top_k=5 x 3 seeds | early band wins at 94.72 % |
| 3 | Teacher scaling 1.5B / 3B / 7B / 14B | not run | does not fit 32 GB; needs A100 80 GB |
| 4 | Causal vs. bidirectional, 5 seeds | done | Qwen 94.53, BERT 94.30, DeBERTa 93.82 |
| 5 | R52, 20NG, Ohsumed, MR, IMDb | partial: R52 only | 87.77 % +/- 0.63 |

Items in the abstract scope that have not been run:

- LLaMA-3.2 and Mistral teachers. The teacher loader and scripts
  exist (`src/teachers/llama_attention.py`,
  `scripts/finetune_all_teachers.sh`) but no LoRA adapter was
  trained on this hardware.
- Phase 2 at full 5-seed resolution and across the full top-k grid
  (the run executed top_k=5 only and 3 seeds per band, not the
  planned 4 top-k values and 5 layer bands).
- Statistical significance for the causal vs. bidirectional claim.
  Paired Wilcoxon (Bonferroni-corrected over 3 pairs) gives
  p = 0.94 / 0.38 / 0.56 at 5 seeds; the experiment is power-
  limited.
- Clause-interpretability inspection that the analysis section of
  the paper draft promises.

Hardware: 1 x Tesla V100-SXM3 32 GB. Total wall-clock of the
executed phases was roughly 7 hours.

Notes on the Phase 4 controls:

- The BERT-base arm reuses the R8 teacher checkpoint from the
  BERT-distilled precursor work (paper-b). It was not re-trained
  here.
- DeBERTa-v3-base was full-fine-tuned for this work
  (5 epochs, lr 2e-5, fp16, 98.04 % eval R8).
- Qwen2.5-1.5B-Instruct was LoRA-fine-tuned with
  `target_modules="all-linear"` and `modules_to_save=["score"]`
  (3 epochs, lr 2e-4, fp16, no QLoRA because the V100 has compute
  capability 7.0 and 4-bit NF4 requires >= 7.5).
- All three teachers feed an identical student configuration:
  10 000 clauses, T=5000, s=10.0, depth=2, hypervector 1024 x 4
  bits, message 512 x 4 bits, 30 epochs of incremental fit.

## Pipeline

```mermaid
flowchart LR
    docs(["Documents"]) --> tok["Qwen tokenizer"]
    tok --> teacher["Fine-tuned Qwen2.5<br/>LoRA classifier head"]
    teacher --> attn["Avg attention<br/>causal mask<br/>mid-late layers"]
    attn --> edges["Top-k edges<br/>per token"]
    edges --> gbuild["Token graph<br/>nodes + edges"]
    gbuild --> tm["GraphTM training"]
    tm --> clf(["Boolean clause<br/>classifier"])

    classDef teach fill:#fef3e2,stroke:#e89c4f,color:#000
    classDef stud fill:#e2f0fb,stroke:#4f8fe8,color:#000

    class tok,teacher,attn teach
    class edges,gbuild,tm,clf stud
```

Orange: the decoder-LM teacher pipeline, used only to derive the
graph topology. After top-k attention edges are extracted, the
teacher is discarded. Blue: the student pipeline, which runs with
no neural component at inference.

## What's new vs. the BERT-distilled work

| Aspect | BERT-distilled GraphTM (paper-b) | This work (as executed) |
|---|---|---|
| Teacher | BERT-base (bidirectional) | Qwen2.5-1.5B-Instruct (causal). LLaMA / Mistral and 3B+ Qwen scripted but not run on this hardware. |
| Attention graph | Dense, symmetric-ish | Lower-triangular DAG, ~3.5x sparser, ~3-5x longer diameter |
| Teacher params | ~110M (full fine-tune) | ~1.5B (LoRA, 18 M trainable) |
| Task alignment | Classification fine-tune | LoRA classification fine-tune, `target_modules="all-linear"` |
| Ablation | None | Causal vs. bidirectional structural prior across 3 teachers x 5 seeds |

## Phase results

5 seeds (42, 123, 456, 789, 1337) per cell, 30 epochs of GraphTM
training, identical student hyperparameters across all teachers.
Per-seed JSONs under `results/phase{1,4,5,2}_*/seed_*/results.json`,
aggregated in `results/master_summary.json`.

### Phase 1: Baseline transfer (Qwen2.5-1.5B-Instruct on R8)

| Configuration | Mean test acc | Std | Seeds |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct + LoRA (causal) | **94.53 %** | 0.26 | 5 |

Reference: BERT-distilled GraphTM (paper-b, A100) reports 94.77 %
mean across 5 seeds on the same R8 splits.

### Phase 4: Causal vs. bidirectional teacher ablation (R8)

| Teacher | Type | Mean test acc | Std |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct + LoRA | causal | **94.53 %** | 0.26 |
| BERT-base-uncased | bidirectional | 94.30 % | 0.42 |
| DeBERTa-v3-base | bidirectional | 93.82 % | 0.35 |

Paired Wilcoxon (two-sided, Bonferroni corrected over 3 pairs):

| Pair | Mean diff | p | p (Bonferroni) |
|---|---|---|---|
| Qwen vs. BERT | +0.35 pp | 0.312 | 0.938 |
| Qwen vs. DeBERTa | +0.70 pp | 0.125 | 0.375 |
| BERT vs. DeBERTa | +0.36 pp | 0.188 | 0.562 |

No pair reaches p < 0.05 with 5 seeds. The mean ranking puts the
causal teacher first, but the experiment is power-limited for a
firm causal-vs-bidirectional claim at this seed count.

Attention-graph topology, first 1000 R8 docs:

| Teacher | Avg degree | Edge symmetry | Mean diameter | Mean nodes |
|---|---|---|---|---|
| Qwen2.5-1.5B (causal) | 1.95 | 0.000 | 62.5 | 63.5 |
| BERT-base (bidir.) | 6.95 | 0.462 | 12.4 | 74.5 |
| DeBERTa-v3 (bidir.) | 6.95 | 0.722 | 20.8 | 72.1 |

The causal graph is sparser (avg degree ~2 vs ~7), strictly
asymmetric (0.00 reciprocal edges), and has a much longer diameter
(62 vs 12-20). The student tolerates this very different topology
without losing accuracy.

### Phase 2: Layer-selection sweep on R8 (Qwen teacher)

| Band | Layers (of 28) | Mean | Std | Seeds |
|---|---|---|---|---|
| early | 2, 6, 10 | **94.72 %** | 0.22 | 3 |
| midlate | 14, 18, 22 | 94.52 % | 0.05 | 3 |
| late | 22, 25, 27 | 94.47 % | 0.24 | 3 |

Early layers (2, 6, 10) edge out the mid-late default we used in
Phase 1, contradicting the BERT folklore that mid-late layers
encode the most useful structure for classification. Worth a
follow-up at full 5-seed and finer-grained `top_k` resolution.

### Phase 5: Extended dataset (Qwen R52)

| Dataset | Mean test acc | Std | Seeds |
|---|---|---|---|
| R52 (52 classes) | 87.77 % | 0.63 | 5 |

R52 is a substantially harder task (52 vs 8 classes); the headline
gap to a fully neural baseline widens, but the pipeline transfers
without modification.

### Phase 3: Teacher scaling

Not run yet. Qwen2.5-3B / 7B / 14B do not fit the LoRA + fp16
configuration in 32 GB; will be re-attempted on A100 80GB.

## Quickstart

```bash
pip install -e .                     # installs the package + deps
export QWEN_TEACHER_DIR=~/model_archive
export BERTGCN_DATA_DIR=~/data_archive/bertgcn_splits

# 1. Fine-tune Qwen2.5-1.5B as an R8 classifier
#    (LoRA, no QLoRA on V100; ~11 min on a single V100 32 GB):
python experiments/teacher_finetune_qwen.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --dataset R8 --seed 42 --no_4bit --dtype fp16

# 2. Run Phase 1: attention extraction + GraphTM training
#    (~5 min extraction + ~6 min for 30 GraphTM epochs):
python experiments/train_phase1_qwen_R8.py --seed 42

# 3. Aggregate 5 seeds (uses the seed-42 extraction cache):
bash scripts/run_phase1_remaining_seeds.sh
```

Configs for each phase live in `configs/`. The training script accepts
`--config` to override defaults.

## Repo layout

```
decoder-attention-distill-graphtm/
├── README.md, LICENSE, CITATION.cff, requirements.txt
├── MODELS.md, pyproject.toml, .gitignore
├── src/
│   ├── teachers/
│   │   ├── base.py             # Teacher abstract interface
│   │   ├── bert_attention.py   # bidirectional baseline (control)
│   │   ├── qwen_attention.py   # primary teacher
│   │   ├── llama_attention.py  # cross-family check
│   │   └── deberta_attention.py # modern bidirectional control
│   ├── graphs/builder.py       # nodes/edges to GraphTM Graphs
│   ├── eval/{logger.py, stats.py}
│   └── utils/{load_bertgcn_splits.py, graph_analysis.py}
├── experiments/
│   ├── teacher_finetune_qwen.py
│   ├── train_phase1_qwen_R8.py
│   ├── sweep_phase2_layers.py
│   ├── sweep_phase3_scaling.py
│   ├── ablation_phase4_causal_vs_bi.py
│   └── scale_phase5_datasets.py
├── scripts/run_phase{1..5}.sh
├── configs/phase{1..5}.yaml
├── tests/
├── docs/research_plan.md       # the full FUTURE_WORK plan
├── PAPER.md                    # paper draft outline
└── results/                    # populated by training runs
```

## External dependencies

- Teacher checkpoints (~3 to 30 GB depending on model). See
  [MODELS.md](MODELS.md) for the expected layout under
  `$QWEN_TEACHER_DIR`. All teachers are reproducible from public
  HuggingFace base models plus the LoRA fine-tuning recipe in
  `experiments/teacher_finetune_qwen.py`.
- BertGCN canonical text-classification splits at
  `$BERTGCN_DATA_DIR`. See
  `src/utils/load_bertgcn_splits.py` for the loader.

## Citation

```bibtex
@misc{decoder_attention_distill_graphtm_2026,
  title  = {Decoder-Only LM Attention Distillation into Graph Tsetlin Machines},
  author = {Anwar},
  year   = {2026},
  note   = {University of Agder, in preparation}
}
```

## License

MIT. See [LICENSE](LICENSE).
