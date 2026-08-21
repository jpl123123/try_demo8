"""SnapKV block press (port of kvpress snapkv_press).

SnapKV scores the non-window keys with the last ``window_size`` queries and
pads the observation window with max+1 so the recent window is never pruned.
The worker feeds per-token attention scores via ``PressInput.scores``; when
the capture chain is unavailable the press degrades to the positional
fallback (recency) — bug D2 (``KVPRESS_ASCEND_PRESS_FALLBACK``).
"""

from __future__ import annotations

from dataclasses import dataclass

from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.scorer_press import ScorerPress


@dataclass
class SnapKVPress(ScorerPress):
    compression_ratio: float = 0.0
    window_size: int = 64
    kernel_size: int = 5

    def score(self, p: PressInput) -> list[float] | None:
        if p.scores is None:
            return None
        scores = [float(s) for s in p.scores]
        n = int(p.total_tokens)
        if len(scores) < n:
            scores.extend([0.0] * (n - len(scores)))
        scores = scores[:n]
        # The observation window is never pruned (SnapKV pads with max+1).
        window = max(1, min(int(self.window_size), n))
        if window > 0 and n > window:
            max_score = max(scores[: n - window]) if scores[: n - window] else 0.0
            for i in range(n - window, n):
                scores[i] = max_score + 1.0
        return scores
