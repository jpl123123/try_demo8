"""kvpress-ascend: kvpress KV-cache compression adapted to vllm-ascend v0.23.0.

Gate discipline (skill vllm-ascend-debugging §2.4 / bug C5):
- when the tool is NOT enabled (``kvpress`` / ``KVPRESS_ASCEND_ENABLE`` unset),
  this package must not import torch/vllm/vllm_ascend at all (zero-import gate);
- the ``.pth`` file imports this module in every vllm process; ``apply()`` is
  idempotent and fail-soft, and honours the shared ``KV_ASCEND_OWNER`` marker
  so kvpress-ascend and SqueezeAttention-ascend can coexist.
"""

from __future__ import annotations

import os

__version__ = "0.3.1"

_APPLIED = False
_DEFERRED_REASON: str | None = None
_APPLY_ERROR: str | None = None


def _truthy(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _both_gates_on() -> bool:
    """kvpress + squeeze both exported (pure env, no cross-package import)."""
    squeeze_on = _truthy(os.environ.get("squeeze")) or _truthy(
        os.environ.get("SQZ_ASCEND_ENABLE")
    )
    return enabled() and squeeze_on


def compose_default() -> bool:
    """Both tools exported and neither policy overrides -> run BOTH in compose
    mode (squeeze budgets + kvpress single eviction).  Real-machine feedback
    2026-08-21: with only owner arbitration the second tool silently deferred."""
    kvpress_policy = (os.environ.get("KVPRESS_ASCEND_POLICY") or "").strip().lower()
    squeeze_policy = (os.environ.get("SQZ_ASCEND_POLICY") or "").strip().lower()
    if not _both_gates_on():
        return False
    if kvpress_policy in ("primary", "defer") or squeeze_policy in ("primary", "defer"):
        return False
    return True


def enabled() -> bool:
    """Master switch: ``kvpress=1`` (alias) or ``KVPRESS_ASCEND_ENABLE=1``."""
    return _truthy(os.environ.get("kvpress")) or _truthy(
        os.environ.get("KVPRESS_ASCEND_ENABLE")
    )


def apply() -> bool:
    """Install the monkeypatches (idempotent). Returns True when installed.

    Never raises: any failure is recorded in ``_APPLY_ERROR`` and the service
    keeps running unoptimised (fail-soft iron rule).
    """
    global _APPLIED, _DEFERRED_REASON, _APPLY_ERROR
    if _APPLIED:
        return True
    if not enabled():
        return False

    # Multi-package arbitration (skill §8 / bug C4/C30): first .pth writer owns
    # the process; we never import the other package to check state.  Compose
    # mode (both packages cooperating on ONE eviction) installs both — and is
    # the DEFAULT whenever both gates are exported without explicit policies.
    policy = (os.environ.get("KVPRESS_ASCEND_POLICY") or "").strip().lower()
    owner = os.environ.get("KV_ASCEND_OWNER")
    compose = compose_default() or policy == "compose"
    if not compose and policy != "primary" and owner is not None and owner != "kvpress_ascend":
        _DEFERRED_REASON = (
            f"KV_ASCEND_OWNER={owner!r} is not kvpress_ascend; "
            "kvpress-ascend defers (export KVPRESS_ASCEND_POLICY=primary to "
            "force, or export both tools for compose mode)"
        )
        try:
            from kvpress_ascend.log import logger

            logger.info("kvpress-ascend deferred: %s", _DEFERRED_REASON)
        except Exception:  # noqa: BLE001
            pass
        return False
    os.environ.setdefault("KV_ASCEND_OWNER", "kvpress_ascend")

    try:
        from kvpress_ascend.engine import install

        _APPLIED = bool(install())
        if _APPLIED:
            from kvpress_ascend.log import logger

            logger.info("kvpress-ascend %s installed (press=%s ratio=%s)",
                        __version__,
                        os.environ.get("KVPRESS_ASCEND_PRESS", "SnapKV"),
                        os.environ.get("KVPRESS_ASCEND_RATIO", "0.5"))
        return _APPLIED
    except Exception as exc:  # noqa: BLE001
        _APPLY_ERROR = f"{type(exc).__name__}: {exc}"
        try:
            from kvpress_ascend.log import logger

            logger.warning("kvpress-ascend apply() failed (service keeps running unoptimised): %s",
                           _APPLY_ERROR)
        except Exception:  # noqa: BLE001
            pass
        return False


def applied() -> bool:
    return _APPLIED


def deferred_reason() -> str | None:
    return _DEFERRED_REASON


def apply_error() -> str | None:
    return _APPLY_ERROR


# .pth entry: attempt installation on interpreter startup.  If vllm/vllm_ascend
# are not installed yet (e.g. python -c "import kvpress_ascend"), install()
# degrades silently and records the reason.
apply()
