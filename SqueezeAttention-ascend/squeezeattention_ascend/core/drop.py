"""SqueezeAttention drop: per-layer streaming window -> kept block ids.

Upstream keeps ``[0, start_size) + 尾部 (window - start_size)`` tokens per
layer (modify_llama_drop.py:463-468).  In vLLM's shared-slot-mapping layout
the physical row is per GROUP, so the group keeps the blocks of its
(min/mean) window; per-layer windows only differ inside a group when the
model has multiple KV groups (MTP/hybrid) — see RISK_REGISTER.md.
"""

from __future__ import annotations

import math
from typing import Sequence


def should_drop(cache_len: int, window_tokens: int) -> bool:
    return int(cache_len) > int(window_tokens)


def drop_block_ids(
    block_ids: Sequence[int],
    block_size: int,
    window_tokens: int,
    start_size: int,
) -> list[int]:
    """Keep sink blocks + recent blocks; the last block always survives.

    Returns [] when there is nothing to keep; the kept list is in row order.
    """
    ids = [int(b) for b in block_ids]
    n = len(ids)
    if n == 0:
        return []
    bs = max(1, int(block_size))
    window = max(0, int(window_tokens))
    start = max(0, int(start_size))
    if window <= 0:
        return ids[-1:]
    sink_blocks = min(n, max(0, math.ceil(start / bs)))
    recent = max(0, window - start)
    recent_blocks = min(n - sink_blocks, max(0, math.ceil(recent / bs)))
    recent_first = max(sink_blocks, n - recent_blocks)  # overlap clamp (K8)
    kept = set(range(sink_blocks))
    kept.update(range(recent_first, n))
    kept.add(n - 1)  # tail protection (current write + draft slots)
    return [ids[i] for i in range(n) if i in kept]
