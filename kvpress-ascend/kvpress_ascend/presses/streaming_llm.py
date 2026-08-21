"""StreamingLLM block press (port of kvpress streaming_llm_press).

Keeps ``start_size`` sink tokens plus the most recent tokens up to the
ratio budget.  Deliberately NOT a ScorerPress (positional method — the
workbench contract requires ``DecodingPress(base_press=StreamingLLMPress())``
to be rejected).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kvpress_ascend.core.block_selection import positional_keep
from kvpress_ascend.presses.base_press import Press, PressInput, PressResult


@dataclass
class StreamingLLMPress(Press):
    compression_ratio: float = 0.0
    start_size: int = 4  # sink tokens (n_sink)

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.start_size >= 0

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
        n_keep = self.n_kept_tokens(p)
        kept = positional_keep(
            p.block_ids,
            int(p.block_size),
            int(p.total_tokens),
            n_keep,
            sink_tokens=int(self.start_size),
        )
        return PressResult(
            kept_block_ids=kept,
            stats={
                "compressed": bool(kept) and len(kept) < len(p.block_ids),
                "n_kept_tokens": n_keep,
                "sink_tokens": int(self.start_size),
            },
        )
