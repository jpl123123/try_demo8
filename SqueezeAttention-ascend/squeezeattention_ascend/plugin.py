"""vllm.general_plugins entry point for SqueezeAttention-ascend."""

from __future__ import annotations


def plugin() -> None:
    from squeezeattention_ascend import apply

    apply()
