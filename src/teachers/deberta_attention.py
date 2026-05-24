"""DeBERTa-v3-base attention teacher (bidirectional control)."""
from __future__ import annotations

from typing import List

from .encoder import EncoderTeacher


class DebertaTeacher(EncoderTeacher):
    """DeBERTa-v3-base, 12 layers. Default selection mirrors BERT-base."""

    def _default_layers(self) -> List[int]:
        L = self.num_layers
        if L == 12:
            return [6, 8, 10]
        return sorted({int(L * 0.50), int(L * 0.65), int(L * 0.80)})
