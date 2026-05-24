"""Bidirectional encoder attention teacher (BERT, DeBERTa).

Used as the Phase 4 control against causal LMs. Same interface as
the causal teacher, different padding side and special-token
handling.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .base import AttentionTeacher


class EncoderTeacher(AttentionTeacher):
    """Concrete teacher for bidirectional encoders. Subclassed by
    BertTeacher and DebertaTeacher to pin family defaults."""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "right"
        self.device = device

        cfg = self.model.config
        self._num_layers = cfg.num_hidden_layers
        self._num_q_heads = cfg.num_attention_heads
        self._num_kv_heads = self._num_q_heads
        self._hidden_size = cfg.hidden_size

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        num_labels: Optional[int] = None,
        device: Optional[str] = None,
    ) -> "EncoderTeacher":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = dict(
            attn_implementation="eager",
            output_attentions=True,
        )
        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, **kwargs
        )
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
        return False

    def _skip_special_tokens(self, tokens):
        # Skip [CLS] and [SEP] for BERT-family, <s> </s> for RoBERTa/DeBERTa.
        skip_start = 1 if tokens and tokens[0] in (
            "[CLS]",
            "<s>",
            "<cls>",
        ) else 0
        skip_end = 1 if tokens and tokens[-1] in (
            "[SEP]",
            "</s>",
            "<sep>",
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
                "outputs.attentions is None. Verify attn_implementation='eager'."
            )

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
