# Research Plan: Decoder-Only LM Attention Distillation

This is the plan this repo implements. Adapted from the FUTURE_WORK
note in the BERT-distilled GraphTM repo.

## Premise

The BERT-distilled GraphTM recovered most of BERT's R8 accuracy
(94.77% mean across 5 seeds) in a pure-Boolean clause learner whose
graph topology was inherited from BERT's attention. The student-side
machinery is teacher-agnostic and consumes nodes and edges, nothing
else. This work asks: does the same trick transfer to decoder-only
LMs, and does the richer relational structure of a larger modern LM
translate into a stronger Boolean student?

## Hypothesis

1. Causal attention (Qwen, LLaMA) yields a lower-triangular DAG
   rather than BERT's bidirectional graph. The student still
   benefits, but the inductive bias differs and may favour different
   datasets.
2. Scaling the teacher (1.5B to 7B to 14B) gives diminishing returns
   once attention patterns saturate. A crossover exists past which
   the extraction cost outweighs the gain.
3. Task-aligned teachers (LoRA-fine-tuned on the downstream task)
   beat raw base or instruct teachers.

## Scope

In scope: R8 first, then R52, 20NG, Ohsumed, IMDb. Teachers
Qwen2.5-{1.5B, 3B, 7B, 14B}, LLaMA-3.2-{1B, 3B}, and
Mistral-7B-Instruct as a cross-family control.

Out of scope: generative tasks (the student is a classifier),
models that don't expose per-head attention via HuggingFace, and
teachers above 14B unless the layer-sweep results justify the
compute.

## Phases

### Phase 1: Baseline transfer (Qwen2.5-1.5B, R8)

LoRA-fine-tune Qwen2.5-1.5B-Instruct on R8 with a classification
head (QLoRA: 4-bit base, rank 16, lr 2e-4, 3 epochs, AdamW,
`target_modules="all-linear"`, `modules_to_save=["score"]`).

Load with `attn_implementation="eager", output_attentions=True,
torch_dtype=torch.bfloat16`. SDPA / FlashAttention return `None` for
attentions, so eager is mandatory.

Mirror the BERT setup: `top_k=5`, layers chosen from the mid-late
band, average across heads. Target: original BERT result within 1
pp.

Implemented in `experiments/train_phase1_qwen_R8.py` driven by
`configs/phase1_qwen_r8.yaml`.

### Phase 2: Layer-selection sweep

Sweep `layers` over `{early, mid, midlate, late, all-pooled}` and
`top_k` over `{3, 5, 8, 12}`. Three seeds per cell to control cost,
full five-seed runs only for the winning configuration. Expectation:
mid-to-late layers dominate, matching the BERT 6/8/10 finding.

Implemented in `experiments/sweep_phase2_layers.py`.

### Phase 3: Teacher scaling ladder

| Teacher | Params | Extraction cost (R8 train, 1x A100) | Expected gain over Phase 1 |
|---|---|---|---|
| Qwen2.5-1.5B | 1.5B | ~10 min | baseline |
| Qwen2.5-3B | 3B | ~25 min | +0.3 to 0.7 pp |
| Qwen2.5-7B | 7B | ~70 min | +0.5 to 1.0 pp |
| Qwen2.5-14B | 14B | ~3 h | likely saturated |

Stop scaling when two consecutive steps yield less than 0.3 pp at
the same seeds. Implemented in `experiments/sweep_phase3_scaling.py`.

### Phase 4: Causal vs. bidirectional ablation

Same dataset (R8), same student hyperparameters, three teachers:

- BERT-base (bidirectional, baseline).
- Qwen2.5-1.5B (causal, comparable order-of-magnitude param count).
- DeBERTa-v3-base (bidirectional, modern encoder control).

Report attention-graph statistics alongside student accuracy:

- Average in/out degree per node.
- Edge symmetry ratio (fraction of edges with a reverse counterpart).
- Graph diameter.
- Per-token attention entropy.

The scientific question: is bidirectional structure intrinsically
more useful for clause learning, or does scale of a causal teacher
compensate? Implemented in
`experiments/ablation_phase4_causal_vs_bi.py`, with graph statistics
collected via `src/utils/graph_analysis.py`.

### Phase 5: Harder datasets

Take the Phase 1 winner and run on R52, 20NG, Ohsumed, and MR using
the BertGCN canonical splits loaded via
`src/utils/load_bertgcn_splits.py`. Track where the causal vs.
bidirectional gap widens or narrows. Longer documents (20NG,
Ohsumed) are where causal attention has the most room to encode
useful long-range structure. Implemented in
`experiments/scale_phase5_datasets.py`.

## Engineering specifics

Attention extraction loads the teacher with
`AutoModelForSequenceClassification.from_pretrained(path,
attn_implementation="eager", output_attentions=True,
torch_dtype=torch.bfloat16)`. Verify `outputs.attentions is not
None` before the first batch.

Causal attention is zero in the upper triangle. The top-k extraction
naturally restricts to valid (lower-triangular) targets, so no code
change is needed beyond the bidirectional version. Side effect:
early tokens have very few candidates while later tokens have many.
Log edges-per-doc histograms.

GQA does not break head averaging. Per-Q-head attention is exposed
at Q-head resolution (KV is expanded by `repeat_kv` before the
softmax), so `attentions[l][b].mean(dim=1)` averages over Q-heads
correctly.

Qwen BPE differs from BERT WordPiece, but the GraphTM treats tokens
as opaque symbols, so semantics do not need to match. Keep the
top-5000-tokens cutoff.

The training code uses `max_len=256` for R8 and R52, 512 for 20NG
and Ohsumed, 128 for MR (short sentences).

Do not wrap inputs in chat templates when using `*-Instruct`
teachers. Attention concentrates on `<|im_start|>` scaffolding and
pollutes the structural signal. Feed raw text directly.

## Evaluation methodology

- 5 seeds per configuration (42, 123, 456, 789, 1337).
- Paired Wilcoxon signed-rank tests via
  `src/eval/stats.py:paired_wilcoxon`, alternative `"greater"` when
  claiming one method beats another.
- Bootstrap 95% CI via `bootstrap_ci`, n=1000 resamples.
- Report mean +/- std and median. Never headline the best seed.
- Bonferroni-correct across multi-comparison tables.

## Compute budget estimate

| Phase | GPU-hours (A100) | Wall clock (1x A100) |
|---|---|---|
| 1 | 4 | half day |
| 2 | 20 | 2 to 3 days |
| 3 | 30 | 3 days |
| 4 | 8 | 1 day |
| 5 | 25 | 2 to 3 days |
| Total | ~85 GPU-h | ~10 days |

Halve the wall-clock with 2x A100 by parallelising seeds. The
extraction step is embarrassingly parallel per document.

## Risks and open questions

Causal attention may be too sparse on short documents. A 30-token R8
headline has 30 * 29 / 2 ~= 435 valid edges under causal masking vs.
870 bidirectional, so `top_k=5` may saturate the available targets
near the head of the sequence. Mitigation: log edges-per-doc
histograms and consider a position-conditional `top_k`.

Instruction-tuned models attend to chat scaffolding. Inspect
attention heatmaps on the first 20 documents before launching a full
sweep.

Large LMs often produce very flat attention distributions, and
top-k can then pick up noise. Sanity check: per-token attention
entropy vs. a small-LM baseline. If entropy is high and accuracy
disappoints, try a temperature-style top-k that requires the k-th
edge to be at least tau times the 1st edge weight.

LoRA fine-tuning needs to be reproducible. Pin LoRA hyperparameters
and data ordering, and hash the resulting adapter weights into the
`dataset_hashes` field of `ExperimentLogger.log_config` so seed
comparisons are honest.
