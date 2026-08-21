"""Press registry + factory for kvpress-ascend.

``build_press(name)`` reads the ``KVPRESS_ASCEND_*`` env knobs (the workbench
``press_factory`` sets them before calling).  Supported names (case
insensitive): SnapKV, StreamingLLM, H2O, PyramidKV, Knorm, TOVA, and the
decode-phase variants ``DecodingKnorm`` / ``DecodingSnapKV`` / ``DecodingH2O``
/ ``DecodingPyramidKV`` / ``DecodingTOVA`` / ``DecodingStreamingLLM``.
"""

from __future__ import annotations

import os
from typing import Any

from kvpress_ascend.presses.base_press import Press
from kvpress_ascend.presses.decoding_press import DecodingPress
from kvpress_ascend.presses.h2o import H2OPress
from kvpress_ascend.presses.knorm import KnormPress
from kvpress_ascend.presses.pyramidkv import PyramidKVPress
from kvpress_ascend.presses.snapkv import SnapKVPress
from kvpress_ascend.presses.streaming_llm import StreamingLLMPress
from kvpress_ascend.presses.tova import TOVAPress

__all__ = [
    "Press",
    "DecodingPress",
    "H2OPress",
    "KnormPress",
    "PyramidKVPress",
    "SnapKVPress",
    "StreamingLLMPress",
    "TOVAPress",
    "build_press",
]


def _f(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _build_single(name: str, ratio: float) -> Press:
    key = name.lower()
    if key == "snapkv":
        return SnapKVPress(
            compression_ratio=ratio,
            window_size=_i("KVPRESS_ASCEND_WINDOW_SIZE", 64),
            kernel_size=_i("KVPRESS_ASCEND_KERNEL_SIZE", 5),
        )
    if key == "streamingllm":
        return StreamingLLMPress(
            compression_ratio=ratio,
            start_size=_i("KVPRESS_ASCEND_START_SIZE", 32),
        )
    if key == "h2o":
        return H2OPress(compression_ratio=ratio)
    if key == "pyramidkv":
        return PyramidKVPress(
            compression_ratio=ratio,
            window_size=_i("KVPRESS_ASCEND_WINDOW_SIZE", 64),
            kernel_size=_i("KVPRESS_ASCEND_KERNEL_SIZE", 5),
            beta=_i("KVPRESS_ASCEND_BETA", 20),
        )
    if key == "knorm":
        return KnormPress(compression_ratio=ratio)
    if key == "tova":
        return TOVAPress(compression_ratio=ratio)
    raise ValueError(f"unknown press name: {name!r}")


def build_press(name: str) -> Any:
    """Build a press from its name + the KVPRESS_ASCEND_* env knobs."""
    raw = str(name or "").strip()
    if not raw:
        raise ValueError("press name must not be empty")
    ratio = _f("KVPRESS_ASCEND_RATIO", 0.5)
    key = raw.lower()
    if key.startswith("decoding"):
        base_name = key[len("decoding"):]
        base = _build_single(base_name, ratio)
        return DecodingPress(
            base_press=base,
            compression_interval=_i("KVPRESS_ASCEND_INTERVAL", 512),
            target_size=_i("KVPRESS_ASCEND_TARGET_SIZE", 1024),
        )
    return _build_single(key, ratio)
