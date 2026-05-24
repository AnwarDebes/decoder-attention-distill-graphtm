#!/usr/bin/env python3
"""LoRA classification fine-tune for decoder-only LMs.

QLoRA with NF4 4-bit base via bitsandbytes. PEFT's recommended
`target_modules="all-linear"` plus `modules_to_save=["score"]`
trains the randomly-initialised classification head while LoRA
adapts every linear layer (excluding `score`, which PEFT auto-
excludes from LoRA).

Works for Qwen2.5, LLaMA-3.2, Mistral, and any other causal LM with
a HuggingFace `*ForSequenceClassification` class. Pass
`--bidirectional` to switch to full fine-tune mode for encoder
teachers (BERT, DeBERTa).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from datasets import Dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from utils.load_bertgcn_splits import load_split


def slugify(model_name: str) -> str:
    return model_name.split("/")[-1].lower().replace(".", "p").replace("-", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF model ID or local path")
    parser.add_argument("--dataset", default="R8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_seq", type=int, default=256)
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--no_4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "fp16", "bf16", "fp32"],
        help="Compute dtype. auto = bf16 on Ampere+, fp16 otherwise.",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--bidirectional",
        action="store_true",
        help="Full fine-tune for encoder teachers (BERT, DeBERTa).",
    )
    args = parser.parse_args()

    if args.dtype == "auto":
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            args.dtype = "bf16" if cc >= (8, 0) else "fp16"
        else:
            args.dtype = "fp32"
    torch_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.dtype]

    if args.load_in_4bit:
        try:
            import bitsandbytes as _  # noqa: F401
        except Exception:
            print(
                "bitsandbytes not usable on this device, falling back to "
                f"full-precision LoRA in {args.dtype}."
            )
            args.load_in_4bit = False

    set_seed(args.seed)

    if args.output_dir is None:
        base = os.environ.get(
            "QWEN_TEACHER_DIR", os.path.expanduser("~/model_archive")
        )
        slug = slugify(args.model)
        args.output_dir = os.path.join(
            base, f"{slug}_{args.dataset.lower()}", f"seed_{args.seed}"
        )
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output: {args.output_dir}")

    print(f"Loading {args.dataset}...")
    split = load_split(args.dataset)
    n_classes = split["n_classes"]
    print(
        f"  Train: {split['n_train']}, Test: {split['n_test']}, Classes: {n_classes}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not args.bidirectional:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    print(f"Loading {args.model}...")
    if args.bidirectional:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=n_classes
        )
    else:
        if args.load_in_4bit:
            from peft import prepare_model_for_kbit_training

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model,
                num_labels=n_classes,
                quantization_config=bnb_cfg,
                torch_dtype=torch_dtype,
            )
            model = prepare_model_for_kbit_training(model)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model, num_labels=n_classes, torch_dtype=torch_dtype
            )

        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            modules_to_save=["score"],
        )
        model = get_peft_model(model, lora_cfg)
        # Cast all trainable params (LoRA adapters + score head) to fp32 so
        # the HF Trainer's fp16 GradScaler can unscale them. The base model
        # stays in the lower-precision torch_dtype.
        for _name, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
        model.print_trainable_parameters()

    model.config.pad_token_id = tokenizer.pad_token_id

    train_ds = Dataset.from_dict(
        {"text": split["train_texts"], "label": split["train_labels"]}
    )
    eval_ds = Dataset.from_dict(
        {"text": split["test_texts"], "label": split["test_labels"]}
    )

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_seq,
            padding=False,
        )

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    eval_ds = eval_ds.map(tokenize, batched=True, remove_columns=["text"])

    def compute_metrics(pred):
        preds = pred.predictions.argmax(-1)
        labels = pred.label_ids
        return {"eval_accuracy": float((preds == labels).mean())}

    collator = DataCollatorWithPadding(tokenizer, padding=True)
    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        bf16=args.dtype == "bf16",
        fp16=args.dtype == "fp16",
        label_names=["labels"],
        remove_unused_columns=False,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    if args.bidirectional:
        trainer.save_model(args.output_dir)
    else:
        model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved teacher to {args.output_dir}")


if __name__ == "__main__":
    main()
