"""BERT-base attention teacher.

Reused from the BERT-distilled work as the bidirectional baseline
for the Phase 4 ablation. Thin subclass of EncoderTeacher with the
canonical BERT-base layer choice (6, 8, 10 of 12).
"""
from __future__ import annotations

from typing import List

from .encoder import EncoderTeacher


class BertTeacher(EncoderTeacher):
    """BERT-base default layers match the BERT-distilled baseline."""

    def _default_layers(self) -> List[int]:
        L = self.num_layers
        if L == 12:
            return [6, 8, 10]
        return sorted({int(L * 0.50), int(L * 0.65), int(L * 0.80)})
