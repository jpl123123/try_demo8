"""SqueezeAttention-ascend env knobs (centralised)."""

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
class SqueezeConfig:
    enabled: bool = False
    ini_size: float = 0.21
    kv_class3: float = 0.08
    start_size: int = 4
    drop_interval: int = 1
    min_compress_tokens: int = 1024
    allow_spec: bool = True
    disable_spec: bool = False
    spec_compress_gids: set[int] = field(default_factory=lambda: {0})
    dry_run: bool = False
    log_enabled: bool = False
    log_core: bool = False
    step_log: bool = True
    policy: str = ""

    @classmethod
    def from_env(cls) -> "SqueezeConfig":
        env = os.environ
        return cls(
            enabled=_truthy(env.get("squeeze")) or _truthy(env.get("SQZ_ASCEND_ENABLE")),
            ini_size=_float(env.get("SQZ_ASCEND_INI_SIZE"), 0.21),
            kv_class3=_float(env.get("SQZ_ASCEND_KV_CLASS3"), 0.08),
            start_size=_int(env.get("SQZ_ASCEND_START_SIZE"), 4),
            drop_interval=_int(env.get("SQZ_ASCEND_DROP_INTERVAL"), 1),
            min_compress_tokens=_int(env.get("SQZ_ASCEND_MIN_TOKENS"), 1024),
            allow_spec=_truthy(env.get("SQZ_ASCEND_ALLOW_SPEC"), True),
            disable_spec=_truthy(env.get("SQZ_ASCEND_DISABLE_SPEC"), False),
            spec_compress_gids=_gids(env.get("SQZ_ASCEND_SPEC_COMPRESS_GIDS"), {0}),
            dry_run=_truthy(env.get("SQZ_ASCEND_DRY_RUN"), False),
            log_enabled=_truthy(env.get("SQZ_ASCEND_LOG"), False),
            log_core=_truthy(env.get("SQZ_ASCEND_LOG_CORE"), False),
            step_log=_truthy(env.get("SQZ_ASCEND_STEP_LOG"), True),
            policy=str(env.get("SQZ_ASCEND_POLICY", "")).strip().lower(),
        )
