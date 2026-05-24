"""LLaMA-3.2 attention teacher.

Thin subclass of CausalLMTeacher. The LLaMA family also uses GQA;
the same averaging strategy applies.
"""
from __future__ import annotations

from typing import List

from .causal_lm import CausalLMTeacher


class LlamaTeacher(CausalLMTeacher):
    """LLaMA-3.2 family. Default layer selection:

      - 1B  (16 layers): [6, 10, 13]
      - 3B  (28 layers): [14, 18, 22]
    """

    def _default_layers(self) -> List[int]:
        L = self.num_layers
        if L <= 18:
            return sorted({int(L * 0.40), int(L * 0.60), int(L * 0.80)})
        return sorted({int(L * 0.50), int(L * 0.65), int(L * 0.80)})
