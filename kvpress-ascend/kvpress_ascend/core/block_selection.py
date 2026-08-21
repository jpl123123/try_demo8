"""Block-level selection helpers shared by the presses.

The vLLM block cache quantizes token selection to block granularity: a kept
block makes ALL of its written tokens visible.  All selection below operates
on ``(block_ids, block_size, total_tokens, per-token scores)`` and returns
kept block ids in original row order.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def token_count_of_block(block_index: int, block_size: int, total_tokens: int) -> int:
    """How many REAL tokens block ``block_index`` covers (last block may be partial)."""
    start = int(block_index) * int(block_size)
    if start >= int(total_tokens):
        return 0
    return min(int(block_size), int(total_tokens) - start)


def block_scores(
    scores: Sequence[float] | None,
    n_blocks: int,
    block_size: int,
    total_tokens: int,
) -> list[float] | None:
    """Aggregate per-token scores into per-block scores (mean of written tokens).

    Returns None when scores are unavailable or shorter than total_tokens
    (caller falls back to positional selection).
    """
    if scores is None:
        return None
    n = int(total_tokens)
    if len(scores) < n:
        return None
    out: list[float] = []
    for b in range(int(n_blocks)):
        start = b * int(block_size)
        count = token_count_of_block(b, int(block_size), n)
        if count <= 0:
            out.append(float("-inf"))
            continue
        chunk = [float(s) for s in scores[start : start + count]]
        out.append(sum(chunk) / len(chunk))
    return out


def topk_blocks(
    block_ids: Sequence[int],
    scores: Sequence[float] | None,
    n_keep: int,
    *,
    force_last: bool = False,
) -> list[int]:
    """Keep the top-``n_keep`` blocks by score, in original row order.

    ``force_last`` guarantees the final block survives (tail protection).
    Ties are broken toward later positions (stable-ish recency preference).
    """
    ids = [int(b) for b in block_ids]
    n = len(ids)
    if n == 0:
        return []
    n_keep = max(0, min(int(n_keep), n))
    if n_keep == 0:
        return []
    if n_keep >= n:
        return list(ids)

    if scores is None or len(scores) != n:
        # Unscored fallback: keep the LAST n_keep blocks (recency).
        kept = set(range(n - n_keep, n))
    else:
        scored = sorted(range(n), key=lambda i: (float(scores[i]), i), reverse=True)
        kept = set(scored[:n_keep])
        if force_last and (n - 1) not in kept:
            # Let the last block yield the lowest-scored kept block (bug A7/K7).
            worst = min(kept, key=lambda i: (float(scores[i]), i))
            kept.discard(worst)
            kept.add(n - 1)
    return [ids[i] for i in range(n) if i in kept]


def positional_keep(
    block_ids: Sequence[int],
    block_size: int,
    total_tokens: int,
    n_keep_tokens: int,
    *,
    sink_tokens: int = 0,
) -> list[int]:
    """StreamingLLM-style positional keep: sink prefix + recent tail.

    ``n_keep_tokens`` is the total token budget; the last block is always kept
    when it holds the current write position (block-aligned recency).
    """
    ids = [int(b) for b in block_ids]
    n = len(ids)
    if n == 0 or n_keep_tokens <= 0:
        return []
    sink_blocks = max(0, math.ceil(int(sink_tokens) / int(block_size)))
    sink_blocks = min(sink_blocks, n)
    recent_tokens = max(0, int(n_keep_tokens) - int(sink_tokens))
    recent_blocks = max(0, math.ceil(recent_tokens / int(block_size)))
    recent_blocks = min(recent_blocks, n - sink_blocks)
    kept = set(range(sink_blocks))
    kept.update(range(n - recent_blocks, n))
    # Tail protection: the block covering the newest token always survives.
    kept.add(n - 1)
    return [ids[i] for i in range(n) if i in kept]


def mean_scores(scores_list: list[Sequence[float] | None], n: int) -> list[float] | None:
    """Element-wise mean of per-token score vectors (layer -> group merge)."""
    valid: list[Sequence[float]] = []
    for scores in scores_list:
        if scores is not None and len(scores) >= n:
            valid.append(scores[:n])
    if not valid:
        return None
    out: list[float] = []
    for t in range(n):
        total = 0.0
        for scores in valid:
            total += float(scores[t])
        out.append(total / len(valid))
    return out
