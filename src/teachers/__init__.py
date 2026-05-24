"""Attention teachers: decoder-only LMs and bidirectional encoder controls.

Each teacher implements the abstract `AttentionTeacher` interface, so
the downstream graph-builder and trainer code is agnostic to the
teacher family.
"""
from .base import AttentionTeacher
from .causal_lm import CausalLMTeacher
from .encoder import EncoderTeacher
from .qwen_attention import QwenTeacher
from .llama_attention import LlamaTeacher
from .bert_attention import BertTeacher
from .deberta_attention import DebertaTeacher

__all__ = [
    "AttentionTeacher",
    "CausalLMTeacher",
    "EncoderTeacher",
    "QwenTeacher",
    "LlamaTeacher",
    "BertTeacher",
    "DebertaTeacher",
]
