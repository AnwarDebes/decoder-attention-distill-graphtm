"""Qwen2.5 attention teacher.

Thin subclass of CausalLMTeacher with Qwen-specific defaults for
layer selection.
"""
from __future__ import annotations

from typing import List

from .causal_lm import CausalLMTeacher


class QwenTeacher(CausalLMTeacher):
    """Qwen2.5 family. Default mid-late layer selection per stack depth:

      - 1.5B (28 layers): [14, 18, 22]
      - 3B   (36 layers): [18, 23, 28]
      - 7B   (28 layers): [14, 18, 22]
      - 14B  (48 layers): [24, 31, 38]

    Override via the `layers=` argument of `extract_attention_graphs`.
    """

    def _default_layers(self) -> List[int]:
        L = self.num_layers
        if L <= 16:
            return [int(L * 0.40), int(L * 0.60), int(L * 0.80)]
        return sorted({int(L * 0.50), int(L * 0.65), int(L * 0.80)})
