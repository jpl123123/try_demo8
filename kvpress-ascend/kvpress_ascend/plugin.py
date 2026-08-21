"""vllm.general_plugins entry point for kvpress-ascend.

vllm loads general plugins in every process (API server / engine-core /
workers) AFTER vllm itself is importable — this guarantees ``apply()`` runs
at the right time even though the ``.pth`` file already tried at interpreter
startup (where vllm may not be importable yet).
"""

from __future__ import annotations


def plugin() -> None:
    from kvpress_ascend import apply

    apply()
