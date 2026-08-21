"""SqueezeAttention-ascend: per-layer KV budgets + streaming drop for
vllm-ascend v0.23.0 (zero-import gate when ``squeeze`` is not exported)."""

from __future__ import annotations

import os

__version__ = "0.3.0"

_APPLIED = False
_DEFERRED_REASON: str | None = None
_APPLY_ERROR: str | None = None


def _truthy(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    return _truthy(os.environ.get("squeeze")) or _truthy(
        os.environ.get("SQZ_ASCEND_ENABLE")
    )


def apply() -> bool:
    global _APPLIED, _DEFERRED_REASON, _APPLY_ERROR
    if _APPLIED:
        return True
    if not enabled():
        return False

    policy = (os.environ.get("SQZ_ASCEND_POLICY") or "").strip().lower()
    owner = os.environ.get("KV_ASCEND_OWNER")
    compose = (
        policy == "compose"
        and os.environ.get("KVPRESS_ASCEND_POLICY", "").strip().lower() == "compose"
    )
    if not compose and policy != "primary" and owner is not None and owner != "squeezeattention_ascend":
        _DEFERRED_REASON = (
            f"KV_ASCEND_OWNER={owner!r} is not squeezeattention_ascend; "
            "SqueezeAttention-ascend defers (use SQZ_ASCEND_POLICY=primary to force)"
        )
        return False
    os.environ.setdefault("KV_ASCEND_OWNER", "squeezeattention_ascend")

    try:
        from squeezeattention_ascend.engine import install

        _APPLIED = bool(install())
        if _APPLIED:
            from squeezeattention_ascend.log import logger

            logger.info(
                "SqueezeAttention-ascend %s installed (ini_size=%s kv_class3=%s)",
                __version__,
                os.environ.get("SQZ_ASCEND_INI_SIZE", "0.21"),
                os.environ.get("SQZ_ASCEND_KV_CLASS3", "0.08"),
            )
        return _APPLIED
    except Exception as exc:  # noqa: BLE001
        _APPLY_ERROR = f"{type(exc).__name__}: {exc}"
        try:
            from squeezeattention_ascend.log import logger

            logger.warning(
                "SqueezeAttention-ascend apply() failed (service keeps running "
                "unoptimised): %s", _APPLY_ERROR,
            )
        except Exception:  # noqa: BLE001
            pass
        return False


def applied() -> bool:
    return _APPLIED


def deferred_reason() -> str | None:
    return _DEFERRED_REASON


def apply_error() -> str | None:
    return _APPLY_ERROR


apply()
