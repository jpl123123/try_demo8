"""Cross-process compression-event transport (independent copy — bug C4)."""

from __future__ import annotations

import pickle
from typing import Any

from squeezeattention_ascend.log import logger

_ATTRIBUTE_NAME = "squeeze_ascend_events"


class SqueezeEventBag:
    def __init__(self, events: list[dict[str, Any]] | None = None) -> None:
        self.events = list(events or [])

    def __getstate__(self) -> dict[str, Any]:
        return {"events": self.events}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.events = list(state.get("events") or [])

    def __reduce__(self):
        return (SqueezeEventBag, (self.events,))


def build_compression_event(
    *,
    req_id: Any,
    step: int,
    press_name: str,
    core_params: str,
    status: str,
    stage: str,
    cache_len_after: int,
    retained_cache_len: int,
    prefill_len: int,
    scheduled_tokens: int,
    num_computed_tokens: int,
    groups: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "req_id": req_id,
        "step": int(step),
        "press": press_name,
        "core_params": core_params,
        "stage": stage,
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
    if not events:
        return output, False
    if output is None:
        return output, False
    bag = SqueezeEventBag(events)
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
        logger.debug("squeeze-ascend attach_events: both channels failed")
        return output, False


def read_events(output: Any, scheduler_output: Any = None) -> list[dict[str, Any]]:
    for source in (output, scheduler_output):
        if source is None:
            continue
        connector = _kv_connector_of(source)
        if connector is not None:
            try:
                bag = getattr(connector, "kv_cache_events", None)
                if isinstance(bag, SqueezeEventBag):
                    return list(bag.events)
            except Exception:  # noqa: BLE001
                pass
        try:
            bag = getattr(source, _ATTRIBUTE_NAME, None)
            if isinstance(bag, SqueezeEventBag):
                return list(bag.events)
        except Exception:  # noqa: BLE001
            pass
    return []


def pickle_round_trip(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bag = SqueezeEventBag(events)
    restored = pickle.loads(pickle.dumps(bag))
    return list(restored.events)
