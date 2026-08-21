"""DecodingPress (port of kvpress decoding_press): decode-phase interval drops.

Keeps the same contract as the workbench: ``should_compress(step,
last_compress_step, cache_len)`` gates interval + target-size, and
``compress`` targets exactly ``target_size`` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

from kvpress_ascend.presses.base_press import PressInput, PressResult
from kvpress_ascend.presses.scorer_press import ScorerPress


def find_target_compression_ratio(k_len: int, target_tokens: int) -> float:
    """Binary search the ratio that yields exactly ``target_tokens`` (kvpress port)."""
    if k_len <= target_tokens:
        return 0.0
    ratio = 1.0 - (target_tokens / k_len)
    low, high = 0.0, 1.0
    for _ in range(20):
        n_kept = int(k_len * (1.0 - ratio))
        if n_kept == target_tokens:
            break
        if n_kept > target_tokens:
            low = ratio
            ratio = (ratio + high) / 2.0
        else:
            high = ratio
            ratio = (low + ratio) / 2.0
    return ratio


@dataclass
class DecodingPress:
    """Wraps a ScorerPress; only operates during decoding."""

    base_press: ScorerPress
    compression_interval: int = 512
    target_size: int = 2048

    def __post_init__(self) -> None:
        assert isinstance(self.base_press, ScorerPress), (
            "DecodingPress requires a ScorerPress as input"
        )
        assert self.compression_interval > 0
        assert self.target_size > 0

    def should_compress(self, *, step: int, last_compress_step: int, cache_len: int) -> bool:
        if cache_len < self.target_size:
            return False
        return (int(step) - int(last_compress_step)) >= self.compression_interval

    def compress(self, p: PressInput) -> PressResult:
        k_len = int(p.total_tokens)
        ratio = find_target_compression_ratio(k_len, int(self.target_size))
        original = self.base_press.compression_ratio
        self.base_press.compression_ratio = ratio
        try:
            return self.base_press.compress(p)
        finally:
            self.base_press.compression_ratio = original
