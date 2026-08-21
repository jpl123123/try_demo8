"""Scheduler-side reclaim for squeeze drop events (independent copy — bug C4;
same validation semantics as kvpress-ascend's scheduler_patch)."""

from __future__ import annotations

from typing import Any

from squeezeattention_ascend.log import logger


def _resolve_managers(scheduler: Any) -> list[Any] | None:
    managers = getattr(scheduler, "kv_cache_managers", None)
    if isinstance(managers, (list, tuple)) and managers:
        return list(managers)
    kcm = getattr(scheduler, "kv_cache_manager", None)
    coordinator = getattr(kcm, "coordinator", None)
    managers = getattr(coordinator, "single_type_managers", None)
    if isinstance(managers, (list, tuple)) and managers:
        return list(managers)
    return None


def _free_reclaimed_blocks(manager: Any, removed_blocks: list[Any]) -> bool:
    pool = getattr(manager, "block_pool", None)
    if pool is None:
        return False
    if not removed_blocks:
        return True
    maybe_evict = getattr(pool, "_maybe_evict_cached_block", None)
    for block in removed_blocks:
        if callable(maybe_evict):
            try:
                maybe_evict(block)
            except Exception:  # noqa: BLE001
                continue
    pool.free_blocks(reversed(removed_blocks))
    return True


def apply_compression_events(scheduler: Any, events: list[dict[str, Any]]) -> int:
    managers = _resolve_managers(scheduler)
    if managers is None:
        return 0
    freed_total = 0
    for event in events or []:
        if not isinstance(event, dict):
            continue
        if event.get("status") != "applied":
            continue
        req_id = event.get("req_id")
        if req_id is None:
            continue
        groups = event.get("groups") or []
        for group in groups:
            if not isinstance(group, dict):
                continue
            gid = group.get("gid")
            after = group.get("block_ids_after")
            if not isinstance(gid, int) or gid < 0 or gid >= len(managers):
                continue
            if not isinstance(after, list) or not all(isinstance(b, int) for b in after):
                continue
            manager = managers[gid]
            req_blocks = manager.req_to_blocks.get(req_id)
            if not req_blocks:
                continue
            if getattr(manager, "block_pool", None) is None:
                continue
            before = group.get("block_ids_before")
            original_count = len(before) if isinstance(before, list) else len(req_blocks)
            if len(set(after)) != len(after):
                raise ValueError(
                    f"squeeze-ascend reclaim: duplicate kept block ids req={req_id} "
                    f"gid={gid} after={after}"
                )
            if len(after) > original_count:
                raise ValueError(
                    f"squeeze-ascend reclaim: oversized kept list req={req_id} "
                    f"gid={gid} kept={len(after)} > original={original_count}"
                )
            prefix = list(req_blocks[:original_count])
            tail = list(req_blocks[original_count:])
            prefix_ids = [block.block_id for block in prefix]
            prefix_set = set(prefix_ids)
            unknown = [b for b in after if b not in prefix_set]
            if unknown:
                logger.warning(
                    "squeeze-ascend reclaim: unknown blocks req=%s gid=%s missing=%s "
                    "-> skip group (scheduler view not yet synced)",
                    req_id, gid, unknown,
                )
                continue
            after_set = set(after)
            kept = [block for block in prefix if block.block_id in after_set]
            removed = [block for block in prefix if block.block_id not in after_set]
            try:
                if not _free_reclaimed_blocks(manager, removed):
                    continue
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "squeeze-ascend reclaim: free failed req=%s gid=%s: %s: %s",
                    req_id, gid, type(exc).__name__, exc,
                )
                continue
            manager.req_to_blocks[req_id] = kept + tail
            if req_id in manager.num_cached_block:
                manager.num_cached_block[req_id] = min(
                    int(manager.num_cached_block[req_id]), len(kept) + len(tail)
                )
            freed_total += len(removed)
    return freed_total
