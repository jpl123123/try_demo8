"""Effective-input overrides (triattention essence — mtp-effective-override.md).

After block-table compression, the logical ``num_computed_tokens`` no longer
matches the physical kept length.  The patched ``_prepare_inputs`` rebases
positions / slot mapping / seq_lens onto the compacted coordinate space:

    effective_before_step = cache_len_after + (scheduler_nct - nct_at_compress)
    pos_delta             = effective_before_step - scheduler_nct   # always <= 0
    seq_len               = effective_before_step + q_len           # clamped to capacity

Only rows with ``delta < 0`` (actually compressed) receive overrides; native
semantics are kept for all other requests (sparse override).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RequestOverride:
    """Per-request input override for one scheduled step."""

    req_idx: int
    effective_base: int
    pos_delta: int


def blocks_needed_for(tokens: int, block_size: int) -> int:
    if tokens <= 0 or block_size <= 0:
        return 0
    return (tokens + block_size - 1) // block_size


def effective_base_before_step(state: Any, scheduler_nct: int) -> int | None:
    """Effective pre-step cache length for a compressed request.

    Returns None when the request has never been compressed (no override).
    """
    if state is None:
        return None
    compression_count = getattr(state, "compression_count", 0)
    if not isinstance(compression_count, int) or compression_count <= 0:
        return None
    cache_len_after = int(getattr(state, "cache_len_after", 0) or 0)
    nct_at_compress = int(getattr(state, "nct_at_compress", 0) or 0)
    scheduler_nct = int(scheduler_nct or 0)
    return cache_len_after + max(0, scheduler_nct - nct_at_compress)


def effective_seq_len(effective_base: int, q_len: int) -> int:
    return int(effective_base) + int(q_len)


def clamp_seq_len_to_capacity(seq_len: int, capacity: int | None) -> int:
    if capacity is None or int(capacity) <= 0:
        return int(seq_len)
    return min(int(seq_len), int(capacity))


def build_request_overrides(
    state_store: Any,
    scheduler_output: Any,
    req_id_to_index: dict[Any, int],
) -> dict[int, RequestOverride]:
    """Build {req_idx: RequestOverride} for every compressed request scheduled
    this step (sparse: only negative deltas)."""
    out: dict[int, RequestOverride] = {}
    if state_store is None or scheduler_output is None or not isinstance(req_id_to_index, dict):
        return out

    for req_id, scheduler_nct in _iter_cached_nct(scheduler_output):
        req_idx = req_id_to_index.get(req_id)
        if not isinstance(req_idx, int):
            continue
        state = state_store.get(req_id) if hasattr(state_store, "get") else None
        if state is None:
            continue
        effective_base = effective_base_before_step(state, scheduler_nct)
        if effective_base is None:
            continue
        delta = effective_base - int(scheduler_nct)
        if delta >= 0:
            continue  # never compressed or base not below logical progress
        out[req_idx] = RequestOverride(
            req_idx=req_idx,
            effective_base=effective_base,
            pos_delta=delta,
        )
    return out


def _iter_cached_nct(scheduler_output: Any):
    """Yield (req_id, num_computed_before_step) for cached requests.

    Handles both the workbench fake (``cached=[(req_id, nct), ...]``) and the
    real vllm V1 scheduler output (``scheduled_cached_reqs.req_ids`` +
    ``.num_computed_tokens``).
    """
    cached = getattr(scheduler_output, "cached", None)
    if isinstance(cached, (list, tuple)):
        for item in cached:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                yield item[0], int(item[1])
        return
    req_data = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if req_data is None:
        return
    req_ids = getattr(req_data, "req_ids", None)
    nct_list = getattr(req_data, "num_computed_tokens", None)
    if isinstance(req_ids, (list, tuple)) and isinstance(nct_list, (list, tuple)):
        for req_id, nct in zip(req_ids, nct_list):
            yield req_id, int(nct)


def build_effective_slot_positions(
    positions_np: np.ndarray,
    req_indices: np.ndarray,
    overrides: dict[int, RequestOverride],
) -> np.ndarray | None:
    """Rebase positions per overridden row: ``effective_base + arange(q_len)``.

    Returns None when there is nothing to change (native positions kept).
    """
    if overrides is None or not overrides:
        return None
    if positions_np is None or req_indices is None:
        return None
    if int(req_indices.size) == 0 or int(positions_np.size) == 0:
        return None
    out = np.array(positions_np, dtype=np.int64, copy=True)
    changed = False
    for req_idx, override in overrides.items():
        row = int(req_idx)
        token_indices = np.nonzero(req_indices == row)[0]
        if token_indices.size == 0:
            continue
        base = int(override.effective_base)
        if base >= int(positions_np[token_indices[0]]):
            continue  # delta >= 0: native semantics
        out[token_indices] = base + np.arange(int(token_indices.size), dtype=np.int64)
        changed = True
    return out if changed else None
