"""kvpress-ascend logger: prefix [kvpress-ascend], ASCII messages only (bug G22)."""

from __future__ import annotations

import logging

logger = logging.getLogger("kvpress_ascend")
logger.addHandler(logging.NullHandler())
logger.setLevel(logging.INFO)


def log_core(message: str) -> None:
    """[CORE] heartbeat line proving the patch entered core code + core params."""
    logger.info("[kvpress-ascend][CORE] %s", message)


def log_step(message: str) -> None:
    logger.info("[kvpress-ascend][STEP] %s", message)
