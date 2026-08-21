"""ScorerPress: score-based block selection (port of kvpress scorer_press)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from kvpress_ascend.core.block_selection import block_scores, topk_blocks
from kvpress_ascend.presses.base_press import (
    Press,
    PressInput,
    PressResult,
    pad_scores,
)


@dataclass
class ScorerPress(Press):
    """Select blocks by per-token scores (higher = more important).

    ``score()`` subclasses return per-token scores; when scores are missing
    the press degrades to recency (keep the last n_keep blocks) so compression
    always happens (bug D2 fallback).
    """

    def score(self, p: PressInput) -> list[float] | None:
        raise NotImplementedError

    def n_kept_tokens(self, p: PressInput) -> int:
        n = int(p.total_tokens * (1.0 - self.compression_ratio))
        if p.budget_tokens is not None:
            n = min(n, max(0, int(p.budget_tokens)))
        return n

    def compress(self, p: PressInput) -> PressResult:
        if self.compression_ratio == 0:
            return self._noop(p)
        if not p.block_ids:
            return PressResult(kept_block_ids=[], stats={"compressed": False, "reason": "empty"})
        scores = pad_scores(self.score(p), p.total_tokens)
        n_keep = int(math.ceil(self.n_kept_tokens(p) / max(1, int(p.block_size))))
        bscores = block_scores(scores, len(p.block_ids), int(p.block_size), int(p.total_tokens))
        kept = topk_blocks(p.block_ids, bscores, max(0, n_keep))
        return PressResult(
            kept_block_ids=kept,
            stats={
                "compressed": bool(kept) and len(kept) < len(p.block_ids),
                "scored": scores is not None,
                "n_kept_tokens": self.n_kept_tokens(p),
            },
        )
