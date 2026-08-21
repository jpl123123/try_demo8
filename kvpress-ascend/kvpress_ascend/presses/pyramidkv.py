"""PyramidKV block press (port of kvpress pyramidkv_press).

SnapKV scoring plus a per-layer pyramid budget (lower layers keep more).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kvpress_ascend.core.block_selection import block_scores, topk_blocks
from kvpress_ascend.presses.base_press import PressInput, PressResult, pad_scores
from kvpress_ascend.presses.snapkv import SnapKVPress


@dataclass
class PyramidKVPress(SnapKVPress):
    compression_ratio: float = 0.0
    window_size: int = 64
    kernel_size: int = 5
    beta: int = 20

    def __post_init__(self) -> None:
        SnapKVPress.__post_init__(self)
        assert self.beta >= 1, "Beta should be >= 1"

    def get_layer_budget(self, p: PressInput) -> int:
        q_len = int(p.total_tokens)
        window = int(self.window_size)
        # Formula ported from kvpress/presses/pyramidkv_press.py.
        max_capacity_prompt = window + q_len * (1.0 - self.compression_ratio)
        min_num = (max_capacity_prompt - window) / float(self.beta)
        max_num = (max_capacity_prompt - window) * 2.0 - min_num
        if max_num >= q_len - window:
            max_num = q_len - window
            min_num = (max_capacity_prompt - window) * 2.0 - max_num
        if not (q_len >= max_num >= min_num >= window):
            return round(q_len * (1.0 - self.compression_ratio))
        num_layers = max(1, int(p.num_layers or 1))
        steps = (max_num - min_num) / (num_layers - 1) if num_layers > 1 else 0.0
        return round(max_num - int(p.layer_idx or 0) * steps)

    def compress(self, p: PressInput) -> PressResult:
        if self.compression_ratio == 0:
            return self._noop(p)
        if not p.block_ids:
            return PressResult(kept_block_ids=[], stats={"compressed": False, "reason": "empty"})
        scores = pad_scores(self.score(p), p.total_tokens)
        n_keep_tokens = max(0, self.get_layer_budget(p))
        n_keep = int(math.ceil(n_keep_tokens / max(1, int(p.block_size))))
        bscores = block_scores(scores, len(p.block_ids), int(p.block_size), int(p.total_tokens))
        kept = topk_blocks(p.block_ids, bscores, n_keep)
        return PressResult(
            kept_block_ids=kept,
            stats={
                "compressed": bool(kept) and len(kept) < len(p.block_ids),
                "n_kept_tokens": n_keep_tokens,
                "scored": scores is not None,
            },
        )
