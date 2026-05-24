# Teacher Checkpoints

This work uses LoRA-fine-tuned decoder-only LMs as attention teachers,
plus two bidirectional controls (BERT, DeBERTa-v3) for the Phase 4
ablation. Base weights come from HuggingFace; adapter weights are
trained locally.

## Default layout

```
$QWEN_TEACHER_DIR/                # default: ~/model_archive
├── qwen2p5_1p5b_R8/seed_42/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer.json (etc.)
├── qwen2p5_3b_R8/seed_42/
├── qwen2p5_7b_R8/seed_42/
├── qwen2p5_14b_R8/seed_42/
├── llama3p2_1b_R8/seed_42/
├── llama3p2_3b_R8/seed_42/
└── mistral_7b_R8/seed_42/

$BERT_TEACHER_DIR/                # default: ~/model_archive
└── bert_teacher_R8/seed_42/      # reused from the BERT-distilled work
    └── checkpoint-<step>/
```

## Environment variables

```bash
export QWEN_TEACHER_DIR=~/model_archive
export BERT_TEACHER_DIR=~/model_archive
export BERTGCN_DATA_DIR=~/data_archive/bertgcn_splits
```

## Fine-tuning recipe (LoRA classification)

QLoRA classification fine-tune. The script
`experiments/teacher_finetune_qwen.py` automates this for any
HuggingFace causal LM.

| Setting | Value |
|---|---|
| Base | `Qwen/Qwen2.5-1.5B-Instruct` (etc.) |
| Quantisation | 4-bit NF4 (bitsandbytes) |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| target_modules | `"all-linear"` (auto-excludes the `score` head) |
| modules_to_save | `["score"]` (saves the randomly-initialised classifier head) |
| lr | 2e-4 |
| Batch size | 8 (grad-accum 4 if needed) |
| Epochs | 3 |
| Max seq | 256 |
| Padding side | `"left"` (decoder-LM convention) |
| Pad token | `tokenizer.pad_token = tokenizer.eos_token` (Instruct variants) |

Rationale for `target_modules="all-linear"`: per the PEFT docs,
QLoRA with LoRA on all linear layers matches full fine-tuning quality;
the attention-only 4-tuple (`q_proj, k_proj, v_proj, o_proj`) is the
cheap-baseline alternative. With `"all-linear"` PEFT auto-excludes the
output head, so `modules_to_save=["score"]` is required to actually
train the (randomly-initialised) classification head.

Padding and pooling rationale: `Qwen2ForSequenceClassification` (and
the unified `GenericForSequenceClassification` it now inherits from)
pools the **last non-pad token** in a mask-aware way, so either
padding side works. `padding_side="left"` is the decoder-LM
convention and matches the generation-time pattern, so we adopt it.
For Qwen2.5 **Instruct** variants reusing EOS as pad is the standard
pattern. For Qwen2.5 **Base** variants do not reuse EOS as pad
(known "Inf gens" pathology); use a dedicated pad token instead.

LLaMA-3.2 and Mistral use the same hyperparameters. Raise LoRA rank
to 32 for 7B+ teachers if validation accuracy plateaus.

## Bidirectional controls (Phase 4)

| Model | HuggingFace ID | Notes |
|---|---|---|
| BERT-base | `bert-base-uncased` | reused checkpoint from the BERT-distilled work |
| DeBERTa-v3-base | `microsoft/deberta-v3-base` | full-parameter fine-tune (no LoRA) |

DeBERTa-v3 is small enough to full-finetune in roughly a GPU-hour. See
`experiments/teacher_finetune_qwen.py --bidirectional` for the path
that skips quantisation and LoRA.

## Verifying a teacher

```bash
python -c "
from src.teachers.qwen_attention import QwenTeacher
t = QwenTeacher.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct',
                                adapter_path='$QWEN_TEACHER_DIR/qwen2p5_1p5b_R8/seed_42')
print('layers:', t.num_layers, 'Q-heads:', t.num_q_heads, 'KV-heads:', t.num_kv_heads)
print('attention test:', t.extract_attention(['hello world']).shape)
"
```

## Notes on GQA and attention shape

Qwen2.5 uses Grouped-Query Attention. The output of
`output_attentions=True` is `(batch, num_attention_heads, seq, seq)`
at **Q-head resolution**: `repeat_kv` expands the KV tensor inside the
attention forward before the softmax, so the attention matrix is
computed per Q-head. Averaging over `num_attention_heads` is therefore
the right reduction (12 heads for Qwen2.5-1.5B, 16 for 3B, 28 for 7B,
40 for 14B). The KV-head count (2, 2, 4, 8 respectively) is irrelevant
to the extraction.

`attn_implementation="eager"` is mandatory: SDPA and FlashAttention
materialise no attention matrix and silently return `None` (or fall
back to eager with a warning).

Minimum transformers version: 4.45 (Qwen2.5 explicit support).

## Reproducibility

- Pin LoRA hyperparameters in the config under `configs/`.
- Set the global seed via `transformers.set_seed(SEED)` (handled in
  the script).
- Hash adapter weights with `sha256sum adapter_model.safetensors` and
  log into `ExperimentLogger.log_config(dataset_hashes={...})`.
