"""TOVA block press (port of kvpress tova_press): last-query attention scores."""

from __future__ import annotations

from dataclasses import dataclass

from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.scorer_press import ScorerPress


@dataclass
class TOVAPress(ScorerPress):
    compression_ratio: float = 0.0

    def score(self, p: PressInput) -> list[float] | None:
        if p.scores is None:
            return None
        scores = [float(s) for s in p.scores]
        n = int(p.total_tokens)
        if len(scores) < n:
            scores.extend([0.0] * (n - len(scores)))
        scores = scores[:n]
        # The last token is never pruned (TOVA pads with max+1).
        if n > 1:
            scores[-1] = max(scores[:-1]) + 1.0 if scores[:-1] else 1.0
        return scores
