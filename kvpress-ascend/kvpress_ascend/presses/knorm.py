"""Knorm block press (port of kvpress knorm_press): -||key||_2 scores."""

from __future__ import annotations

from dataclasses import dataclass

from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.scorer_press import ScorerPress


@dataclass
class KnormPress(ScorerPress):
    compression_ratio: float = 0.0

    def score(self, p: PressInput) -> list[float] | None:
        # The worker fills PressInput.scores with key-norm scores; when keys
        # are unreadable scores are None and the scorer degrades to recency.
        if p.scores is None:
            return None
        return [float(s) for s in p.scores]
