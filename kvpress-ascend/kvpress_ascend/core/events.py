"""Cross-process compression-event transport (skill §2.5 / triattention port).

The worker compresses; the engine-core must reclaim the freed blocks.  In the
V1 async path ``execute_model`` returns ``None`` and ordinary ``setattr`` on
the output is dropped by cloudpickle, so events travel through a DECLARED
field of the runner output: ``ModelRunnerOutput.kv_connector_output.kv_cache_events``
(vllm.v1.outputs.KVConnectorOutput).  When vllm is unavailable (tests, or a
process without vllm), we fall back to plain attributes on the output /
scheduler output (in-process path).
"""

from __future__ import annotations

import pickle
from typing import Any

from kvpress_ascend.log import logger

_ATTRIBUTE_NAME = "kvpress_ascend_events"


class KVPressEventBag:
    """Picklable event bag (explicit state protocol — bug E-series)."""

    def __init__(self, events: list[dict[str, Any]] | None = None) -> None:
        self.events = list(events or [])

    def __getstate__(self) -> dict[str, Any]:
        return {"events": self.events}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.events = list(state.get("events") or [])

    def __reduce__(self):
        return (KVPressEventBag, (self.events,))


def build_compression_event(
    *,
    req_id: Any,
    step: int,
    press_name: str,
    core_params: str,
    status: str,
    reason: str,
    cache_len_after: int,
    retained_cache_len: int,
    prefill_len: int,
    scheduled_tokens: int,
    num_computed_tokens: int,
    groups: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one compression event dict (the worker->scheduler payload)."""
    return {
        "status": status,
        "req_id": req_id,
        "step": int(step),
        "press": press_name,
        "core_params": core_params,
        "reason": reason,
        "cache_len_after": int(cache_len_after),
        "retained_cache_len": int(retained_cache_len),
        "prefill_len": int(prefill_len),
        "scheduled_tokens": int(scheduled_tokens),
        "num_computed_tokens": int(num_computed_tokens),
        "groups": list(groups or []),
        "stats": dict(stats or {}),
    }


def _kv_connector_of(output: Any) -> Any | None:
    try:
        return getattr(output, "kv_connector_output", None)
    except Exception:  # noqa: BLE001
        return None


def attach_events(output: Any, events: list[dict[str, Any]]) -> tuple[Any, bool]:
    """Attach ``events`` to ``output``; returns (output, attached).

    Priority: declared ``kv_connector_output.kv_cache_events`` (real vllm
    cross-process channel) -> plain attribute fallback.  Never raises.
    """
    if not events:
        return output, False
    if output is None:
        return output, False
    bag = KVPressEventBag(events)
    connector = _kv_connector_of(output)
    if connector is not None:
        try:
            connector.kv_cache_events = bag
            return output, True
        except Exception:  # noqa: BLE001
            pass
    try:
        setattr(output, _ATTRIBUTE_NAME, bag)
        return output, True
    except Exception:  # noqa: BLE001
        logger.debug("attach_events: both channels failed (frozen output?)")
        return output, False


def read_events(output: Any, scheduler_output: Any = None) -> list[dict[str, Any]]:
    """Read events from an output (and/or scheduler-output fallback)."""
    for source in (output, scheduler_output):
        if source is None:
            continue
        connector = _kv_connector_of(source)
        if connector is not None:
            try:
                bag = getattr(connector, "kv_cache_events", None)
                if isinstance(bag, KVPressEventBag):
                    return list(bag.events)
            except Exception:  # noqa: BLE001
                pass
        try:
            bag = getattr(source, _ATTRIBUTE_NAME, None)
            if isinstance(bag, KVPressEventBag):
                return list(bag.events)
            if isinstance(bag, list):
                return [e for e in bag if isinstance(e, dict)]
        except Exception:  # noqa: BLE001
            pass
    return []


def pickle_round_trip(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Explicit pickle round-trip (used by tests / debug)."""
    bag = KVPressEventBag(events)
    restored = pickle.loads(pickle.dumps(bag))
    return list(restored.events)
