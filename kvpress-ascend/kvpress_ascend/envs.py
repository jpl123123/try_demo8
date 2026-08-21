"""Central env-var definitions for kvpress-ascend (skill §2.4: all knobs here).

Every variable is read through :class:`KVPressAscendConfig` so tests can reset
the whole package state by clearing ``KVPRESS_ASCEND_*`` + the ``kvpress`` alias.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _truthy(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(raw: str | None, default: float) -> float:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _int(raw: str | None, default: int) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _gids(raw: str | None, default: set[int]) -> set[int]:
    if raw is None or str(raw).strip() == "":
        return set(default)
    out: set[int] = set()
    for part in str(raw).split(","):
        part = part.strip()
        if part == "":
            continue
        try:
            out.add(int(part))
        except ValueError:
            continue
    return out or set(default)


@dataclass
class KVPressAscendConfig:
    """All knobs of kvpress-ascend (defaults are safe for the workbench suite).

    NOTE (bug C11): no aggressive ``max(floor, ...)`` on budget knobs — small
    test budgets must be honoured.
    """

    enabled: bool = False
    press_name: str = "SnapKV"
    ratio: float = 0.5
    start_size: int = 32            # StreamingLLM sink tokens
    min_compress_tokens: int = 1024
    window_size: int = 64           # SnapKV observation window
    kernel_size: int = 5
    beta: int = 20                  # PyramidKV
    target_size: int = 1024         # DecodingPress target
    compression_interval: int = 512
    allow_spec: bool = True         # MTP-safe overrides enable compression under spec
    disable_spec: bool = False      # kill switch
    spec_compress_gids: set[int] = field(default_factory=lambda: {0})
    mid_prefill: bool = True        # progressive anchors (bug G17 / B2)
    mid_prefill_budget: int = 16384
    mid_prefill_refresh: int = 16384
    press_fallback: str = "streaming"  # D2: no-window fallback
    dry_run: bool = False
    log_enabled: bool = False
    log_core: bool = False
    step_log: bool = True
    policy: str = ""

    @classmethod
    def from_env(cls) -> "KVPressAscendConfig":
        env = os.environ
        enabled = _truthy(env.get("kvpress")) or _truthy(env.get("KVPRESS_ASCEND_ENABLE"))
        return cls(
            enabled=enabled,
            press_name=str(env.get("KVPRESS_ASCEND_PRESS", "SnapKV")).strip(),
            ratio=_float(env.get("KVPRESS_ASCEND_RATIO"), 0.5),
            start_size=_int(env.get("KVPRESS_ASCEND_START_SIZE"), 32),
            min_compress_tokens=_int(env.get("KVPRESS_ASCEND_MIN_TOKENS"), 1024),
            window_size=_int(env.get("KVPRESS_ASCEND_WINDOW_SIZE"), 64),
            kernel_size=_int(env.get("KVPRESS_ASCEND_KERNEL_SIZE"), 5),
            beta=_int(env.get("KVPRESS_ASCEND_BETA"), 20),
            target_size=_int(env.get("KVPRESS_ASCEND_TARGET_SIZE"), 1024),
            compression_interval=_int(env.get("KVPRESS_ASCEND_INTERVAL"), 512),
            allow_spec=_truthy(env.get("KVPRESS_ASCEND_ALLOW_SPEC"), True),
            disable_spec=_truthy(env.get("KVPRESS_ASCEND_DISABLE_SPEC"), False),
            spec_compress_gids=_gids(env.get("KVPRESS_ASCEND_SPEC_COMPRESS_GIDS"), {0}),
            mid_prefill=_truthy(env.get("KVPRESS_ASCEND_MID_PREFILL"), True),
            mid_prefill_budget=_int(env.get("KVPRESS_ASCEND_MID_PREFILL_BUDGET"), 16384),
            mid_prefill_refresh=_int(env.get("KVPRESS_ASCEND_MID_PREFILL_REFRESH"), 16384),
            press_fallback=str(env.get("KVPRESS_ASCEND_PRESS_FALLBACK", "streaming")).strip().lower(),
            dry_run=_truthy(env.get("KVPRESS_ASCEND_DRY_RUN"), False),
            log_enabled=_truthy(env.get("KVPRESS_ASCEND_LOG"), False),
            log_core=_truthy(env.get("KVPRESS_ASCEND_LOG_CORE"), False),
            step_log=_truthy(env.get("KVPRESS_ASCEND_STEP_LOG"), True),
            policy=str(env.get("KVPRESS_ASCEND_POLICY", "")).strip().lower(),
        )
