"""H2O block press (Heavy Hitter Oracle, added by kvpress-ascend).

H2O keeps the highest-scoring "heavy hitter" tokens plus a recent window
(recency is never pruned).  The worker feeds accumulated-attention scores via
``PressInput.scores``; a short score vector is padded with zeros (never
crashes — workbench contract).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kvpress_ascend.core.block_selection import block_scores, topk_blocks
from kvpress_ascend.presses.base_press import PressInput, PressResult, pad_scores
from kvpress_ascend.presses.scorer_press import ScorerPress


@dataclass
class H2OPress(ScorerPress):
    compression_ratio: float = 0.0
    recent_tokens: int = 32  # recency window that is never pruned

    def compress(self, p: PressInput) -> PressResult:
        if self.compression_ratio == 0:
            return self._noop(p)
        if not p.block_ids:
            return PressResult(kept_block_ids=[], stats={"compressed": False, "reason": "empty"})
        n = int(p.total_tokens)
        n_keep = int(n * (1.0 - self.compression_ratio))
        recent = max(1, min(int(self.recent_tokens), n_keep))
        heavy_tokens = n_keep - recent
        heavy_blocks = int(math.ceil(heavy_tokens / max(1, int(p.block_size))))
        recent_blocks = int(math.ceil(recent / max(1, int(p.block_size))))

        scores = pad_scores(p.scores, n)
        ids = [int(b) for b in p.block_ids]
        total_blocks = len(ids)
        recent_blocks = min(recent_blocks, total_blocks)

        if scores is None:
            # Unscored fallback: recency only.
            kept = ids[total_blocks - recent_blocks:]
        else:
            bscores = block_scores(scores, total_blocks, int(p.block_size), n)
            pool = list(range(total_blocks - recent_blocks))  # non-recent blocks
            heavy_pick = topk_blocks(
                [ids[i] for i in pool],
                [bscores[i] for i in pool] if bscores else None,
                min(heavy_blocks, len(pool)),
            )
            heavy_set = set(heavy_pick)
            kept = [
                ids[i] for i in range(total_blocks - recent_blocks) if ids[i] in heavy_set
            ] + ids[total_blocks - recent_blocks:]
        return PressResult(
            kept_block_ids=kept,
            stats={
                "compressed": bool(kept) and len(kept) < total_blocks,
                "n_kept_tokens": n_keep,
                "recent_tokens": recent,
            },
        )
