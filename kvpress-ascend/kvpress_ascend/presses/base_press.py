"""Block-level press interface (port of kvpress's BasePress/ScorerPress).

kvpress works on HF dense caches ``[bsz, kv_heads, seq_len, head_dim]``;
vLLM v1 works on paged block caches.  The port keeps the press MATH
(score semantics, ratio/budget semantics) but operates on
:class:`PressInput` (block ids + per-token scores) and returns kept block ids.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class PressInput:
    """Everything a block-level press needs for one (req, layer-group) call."""

    req_id: Any = None
    block_ids: list[int] = field(default_factory=list)
    block_size: int = 16
    total_tokens: int = 0
    prefill_len: int = 0
    scores: list[float] | None = None  # per-token scores (len == total_tokens)
    layer_idx: int = 0
    num_layers: int = 1
    budget_tokens: int | None = None  # compose: external per-group budget cap
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PressResult:
    kept_block_ids: list[int] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class Press:
    """Base press: validates the ratio and defines the compress() contract."""

    compression_ratio: float = 0.0

    def __post_init__(self) -> None:
        assert 0.0 <= self.compression_ratio < 1.0, (
            f"compression_ratio must be in [0, 1), got {self.compression_ratio}"
        )

    def compress(self, p: PressInput) -> PressResult:
        raise NotImplementedError

    def _noop(self, p: PressInput) -> PressResult:
        return PressResult(
            kept_block_ids=list(p.block_ids),
            stats={"compressed": False, "reason": "ratio_zero"},
        )


def pad_scores(scores: Sequence[float] | None, total_tokens: int) -> list[float] | None:
    """Pad a short score vector with zeros (never crash — bug K6/G14)."""
    if scores is None:
        return None
    out = [float(s) for s in scores]
    n = int(total_tokens)
    if len(out) < n:
        out.extend([0.0] * (n - len(out)))
    return out[:n]
