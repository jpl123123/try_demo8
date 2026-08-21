"""SqueezeAttention-ascend logger: prefix [squeeze-ascend], ASCII only."""

from __future__ import annotations

import logging

logger = logging.getLogger("squeezeattention_ascend")
logger.addHandler(logging.NullHandler())
logger.setLevel(logging.INFO)


def log_core(message: str) -> None:
    logger.info("[squeeze-ascend][CORE] %s", message)


def log_step(message: str) -> None:
    logger.info("[squeeze-ascend][STEP] %s", message)
