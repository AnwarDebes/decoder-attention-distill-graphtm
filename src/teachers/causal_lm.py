"""Causal LM attention teacher (Qwen, LLaMA, Mistral).

Handles all decoder-only LMs uniformly:
- Loads via AutoModelForSequenceClassification + (optional) PEFT adapter.
- Uses `attn_implementation="eager"` so attention tensors are
  materialised (SDPA / FlashAttention return None).
- Left-pads to match the decoder-LM classification convention.
- Averages over Q-heads after GQA expansion (per-head matrix is
  already at Q-head resolution because `repeat_kv` expands KV before
  the softmax in HF's Qwen2 / LLaMA modeling code).
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .base import AttentionTeacher


class CausalLMTeacher(AttentionTeacher):
    """Concrete teacher for any HuggingFace causal LM with classification
    head. Subclassed by QwenTeacher, LlamaTeacher, MistralTeacher to
    pin model-family defaults."""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        cfg = self.model.config
        self._num_layers = cfg.num_hidden_layers
        self._num_q_heads = cfg.num_attention_heads
        self._num_kv_heads = getattr(
            cfg, "num_key_value_heads", cfg.num_attention_heads
        )
        self._hidden_size = cfg.hidden_size

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        adapter_path: Optional[str] = None,
        num_labels: Optional[int] = None,
        load_in_4bit: bool = False,
        device: Optional[str] = None,
        torch_dtype: Optional["torch.dtype"] = None,
    ) -> "CausalLMTeacher":
        """Load a causal LM with a classification head.

        Args:
            model_name: HuggingFace ID or local path.
            adapter_path: PEFT adapter directory (LoRA / QLoRA).
            num_labels: classification labels. Required if no adapter
                and no fine-tuned classification head already present.
            load_in_4bit: enable bitsandbytes NF4 quantisation. Auto-
                disabled on devices without compute capability >= 7.5
                or when bitsandbytes cannot be imported.
            device: "cuda" / "cpu". Defaults to cuda if available.
            torch_dtype: model dtype. Defaults to bf16 on Ampere+,
                fp16 on Volta/Turing, fp32 on CPU.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if torch_dtype is None:
            if device == "cuda":
                cc = torch.cuda.get_device_capability(0)
                torch_dtype = (
                    torch.bfloat16 if cc >= (8, 0) else torch.float16
                )
            else:
                torch_dtype = torch.float32

        if load_in_4bit and device == "cuda":
            cc = torch.cuda.get_device_capability(0)
            if cc < (7, 5):
                load_in_4bit = False
            else:
                try:
                    import bitsandbytes as _  # noqa: F401
                except Exception:
                    load_in_4bit = False

        kwargs = dict(
            attn_implementation="eager",
            output_attentions=True,
            torch_dtype=torch_dtype,
        )
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
            )
            kwargs.pop("torch_dtype", None)
        if num_labels is not None:
            kwargs["num_labels"] = num_labels

        if adapter_path is not None:
            from peft import PeftModel

            base = AutoModelForSequenceClassification.from_pretrained(
                model_name, **kwargs
            )
            # Disable sliding-window attention before applying the adapter.
            # Qwen2.5's config has sliding_window=32768 even when use_sliding_window=False,
            # which makes the eager attention path warn loudly. For doc-classification
            # max_len (128 to 512) the window is irrelevant; we turn it off to keep the
            # extraction log clean.
            if getattr(base.config, "sliding_window", None) is not None:
                base.config.sliding_window = None
            if getattr(base.config, "use_sliding_window", False):
                base.config.use_sliding_window = False
            model = PeftModel.from_pretrained(base, adapter_path)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, **kwargs
            )
            if getattr(model.config, "sliding_window", None) is not None:
                model.config.sliding_window = None
            if getattr(model.config, "use_sliding_window", False):
                model.config.use_sliding_window = False

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return cls(model, tokenizer, device=device)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_q_heads(self) -> int:
        return self._num_q_heads

    @property
    def num_kv_heads(self) -> int:
        return self._num_kv_heads

    @property
    def is_causal(self) -> bool:
        return True

    def _skip_special_tokens(self, tokens):
        skip_start = 1 if tokens and tokens[0] in (
            "<|begin_of_text|>",
            "<|endoftext|>",
            "<|im_start|>",
            "<s>",
            "<bos>",
        ) else 0
        skip_end = 1 if tokens and tokens[-1] in (
            "<|endoftext|>",
            "<|im_end|>",
            "</s>",
            "<eos>",
        ) else 0
        return (skip_start, skip_end)

    def extract_attention_batch(
        self, texts: List[str], max_len: int
    ) -> Tuple[List[np.ndarray], List[List[str]]]:
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        attentions = outputs.attentions
        if attentions is None:
            raise RuntimeError(
                "outputs.attentions is None. Verify the model was loaded "
                "with attn_implementation='eager' and output_attentions=True."
            )

        # Stack and average over Q-head dim:
        # tuple of (batch, q_heads, seq, seq) per layer
        # -> (num_layers, batch, seq, seq) -> (batch, num_layers, seq, seq)
        attn_stack = torch.stack(
            [a.float().mean(dim=1) for a in attentions], dim=0
        ).permute(1, 0, 2, 3).cpu().numpy()

        attn_per_doc: List[np.ndarray] = []
        tokens_per_doc: List[List[str]] = []
        input_ids = inputs["input_ids"].cpu().numpy()
        attn_mask = inputs["attention_mask"].cpu().numpy()
        for b in range(input_ids.shape[0]):
            valid = np.where(attn_mask[b] == 1)[0]
            if len(valid) == 0:
                attn_per_doc.append(
                    np.zeros((self._num_layers, 1, 1), dtype=np.float32)
                )
                tokens_per_doc.append(["[EMPTY]"])
                continue
            start, end = int(valid[0]), int(valid[-1]) + 1
            attn_per_doc.append(attn_stack[b, :, start:end, start:end])
            tokens_per_doc.append(
                self.tokenizer.convert_ids_to_tokens(
                    input_ids[b, start:end].tolist()
                )
            )

        return attn_per_doc, tokens_per_doc
