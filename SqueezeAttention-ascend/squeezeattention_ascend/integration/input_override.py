"""Effective-input override for the patched ``_prepare_inputs``.

Independent copy of the kvpress-ascend override machinery inside
SqueezeAttention-ascend (multi-package coexistence rule: NEVER import the
other package — bug C4).  Same semantics: positions rebased to
``effective_base + arange(q_len)``, slot mapping recomputed (v0.23 Triton
path), seq_lens overwritten into the Ascend buffers, positions clamped to
row capacity (fail-soft, bug E2).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from squeezeattention_ascend.log import logger


class RequestOverride:
    __slots__ = ("req_idx", "effective_base", "pos_delta")

    def __init__(self, req_idx: int, effective_base: int, pos_delta: int) -> None:
        self.req_idx = int(req_idx)
        self.effective_base = int(effective_base)
        self.pos_delta = int(pos_delta)


# -- module-level active-override state ---------------------------------------
_active: dict[int, RequestOverride] = {}
_consumed: bool = True
_prep_patch_installed: bool = False


def set_active_overrides(overrides: dict[int, RequestOverride]) -> None:
    global _active, _consumed
    _active = dict(overrides or {})
    _consumed = not _active


def clear_active_overrides() -> None:
    global _active, _consumed
    _active = {}
    _consumed = True


def active_overrides() -> dict[int, RequestOverride]:
    return dict(_active)


def mark_prep_patch_installed() -> None:
    global _prep_patch_installed
    _prep_patch_installed = True


def prep_patch_installed() -> bool:
    return _prep_patch_installed


def overrides_consumed() -> bool:
    return bool(_consumed)


def assert_overrides_consumed() -> None:
    if _active and not _consumed:
        raise RuntimeError(
            "SQZ_ASCEND_OVERRIDES_NOT_CONSUMED: active effective-input "
            "overrides were armed but _prepare_inputs did not apply them"
        )


def _mark_consumed() -> None:
    global _consumed
    _consumed = True


def effective_base_before_step(state: Any, scheduler_nct: int) -> int | None:
    if state is None:
        return None
    compression_count = getattr(state, "compression_count", 0)
    if not isinstance(compression_count, int) or compression_count <= 0:
        return None
    cache_len_after = int(getattr(state, "cache_len_after", 0) or 0)
    nct_at_compress = int(getattr(state, "nct_at_compress", 0) or 0)
    return cache_len_after + max(0, int(scheduler_nct) - nct_at_compress)


def blocks_needed_for(tokens: int, block_size: int) -> int:
    if tokens <= 0 or block_size <= 0:
        return 0
    return (tokens + block_size - 1) // block_size


def build_request_overrides(state_store: Any, scheduler_output: Any,
                            req_id_to_index: dict[Any, int]) -> dict[int, RequestOverride]:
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
            continue
        out[req_idx] = RequestOverride(req_idx, effective_base, delta)
    return out


def _iter_cached_nct(scheduler_output: Any):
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


def build_effective_slot_positions(positions_np, req_indices, overrides):
    if not overrides:
        return None
    if positions_np is None or req_indices is None or int(req_indices.size) == 0:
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
            continue
        out[token_indices] = base + np.arange(int(token_indices.size), dtype=np.int64)
        changed = True
    return out if changed else None


def _inner_tables(block_table: Any) -> list[Any]:
    tables = getattr(block_table, "block_tables", None)
    if isinstance(tables, (list, tuple)) and tables:
        return list(tables)
    return [block_table]


def _table_block_size(table: Any) -> int | None:
    for attr in ("block_size", "logical_block_size", "physical_block_size"):
        try:
            value = int(getattr(table, attr))
        except Exception:  # noqa: BLE001
            continue
        if value > 0:
            return value
    return None


def _table_row_blocks(table: Any, row: int) -> int | None:
    try:
        return int(table.num_blocks_per_row[row])
    except Exception:  # noqa: BLE001
        return None


def _row_capacity_tokens(input_batch: Any, row: int) -> int | None:
    if input_batch is None:
        return None
    block_table = getattr(input_batch, "block_table", None)
    if block_table is None:
        return None
    capacities: list[int] = []
    for table in _inner_tables(block_table):
        bs = _table_block_size(table)
        blocks = _table_row_blocks(table, row)
        if bs is None or blocks is None:
            continue
        capacities.append(bs * blocks)
    return min(capacities) if capacities else None


def _clamp_positions_to_capacity(input_batch, req_indices, effective_positions, num_reqs):
    if effective_positions is None:
        return None
    positions = np.array(effective_positions, dtype=np.int64, copy=True)
    if input_batch is None or req_indices is None or int(req_indices.size) == 0:
        return positions
    warned: set[int] = set()
    req_indices_i64 = req_indices.astype(np.int64, copy=False)
    for row in np.unique(req_indices_i64).tolist():
        row = int(row)
        capacity = _row_capacity_tokens(input_batch, row)
        if capacity is None or capacity <= 0:
            continue
        mask = req_indices_i64 == row
        count = int(mask.sum())
        if count <= 0:
            continue
        if int(positions[mask].max()) < capacity:
            continue
        base = max(0, capacity - count)
        positions[mask] = base + np.arange(count, dtype=np.int64)
        if row not in warned:
            warned.add(row)
            logger.warning(
                "SLOT_POSITION_OOB_CLAMPED: row=%d capacity=%d count=%d "
                "base shifted to %d (fail-soft)",
                row, capacity, count, base,
            )
    return positions


def _validate_block_table_bounds(input_batch, req_indices, seq_lens_np,
                                 effective_positions, num_reqs, validate_seq_lens):
    if effective_positions is None or req_indices is None or int(req_indices.size) == 0:
        return
    positions = np.asarray(effective_positions, dtype=np.int64)
    req_indices_i64 = req_indices.astype(np.int64, copy=False)
    for row in np.unique(req_indices_i64).tolist():
        row = int(row)
        capacity = _row_capacity_tokens(input_batch, row)
        if capacity is None or capacity <= 0:
            continue
        mask = req_indices_i64 == row
        if not bool(mask.any()):
            continue
        max_pos = int(positions[mask].max(initial=-1))
        if max_pos >= capacity:
            logger.warning(
                "SLOT_POSITION_OOB_PROBE: row=%d max_pos=%d capacity=%d",
                row, max_pos, capacity,
            )
        if validate_seq_lens and seq_lens_np is not None and row < int(num_reqs):
            seq_len = int(seq_lens_np[row])
            if seq_len > capacity:
                logger.warning(
                    "SLOT_POSITION_OOB_PROBE: row=%d seq_len=%d capacity=%d",
                    row, seq_len, capacity,
                )


def _runner_positions_np(runner: Any, total: int) -> np.ndarray:
    positions = getattr(runner, "positions", None)
    np_attr = getattr(positions, "np", None)
    if np_attr is not None:
        return np_attr[:total]
    buf = getattr(runner, "_positions_np_buf", None)
    if buf is not None:
        return buf[:total]
    if hasattr(positions, "detach"):
        return positions[:total].detach().cpu().numpy()
    raise RuntimeError("cannot read runner positions buffer")


def _runner_seq_lens_np(runner: Any) -> np.ndarray:
    seq_lens = getattr(runner, "seq_lens", None)
    np_attr = getattr(seq_lens, "np", None)
    if np_attr is not None:
        return np_attr
    optimistic = getattr(runner, "optimistic_seq_lens_cpu", None)
    if isinstance(optimistic, np.ndarray):
        return optimistic
    if hasattr(optimistic, "numpy"):
        return optimistic.numpy()
    if hasattr(seq_lens, "detach"):
        return seq_lens.detach().cpu().numpy()
    raise RuntimeError("cannot read runner seq_lens buffer")


def _runner_device(runner: Any) -> Any:
    import torch

    device = getattr(runner, "device", None)
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device:
        return torch.device(device)
    return torch.device("npu")


def _apply_v1_effective_slot_mapping(runner, req_indices_np, slot_positions_np, num_reqs) -> bool:
    import torch

    block_table = getattr(getattr(runner, "input_batch", None), "block_table", None)
    if block_table is None:
        return False
    compute = getattr(block_table, "compute_slot_mapping", None)
    if not callable(compute):
        return False
    if callable(getattr(block_table, "commit_slot_mapping", None)):
        block_table.compute_slot_mapping(req_indices_np, slot_positions_np)
        block_table.commit_slot_mapping(int(slot_positions_np.size))
        return True
    device = _runner_device(runner)
    positions_gpu = torch.as_tensor(slot_positions_np, device=device, dtype=torch.int64)
    query_start_loc = getattr(runner, "query_start_loc", None)
    qsl_gpu = getattr(query_start_loc, "gpu", None)
    if qsl_gpu is None and isinstance(query_start_loc, torch.Tensor):
        qsl_gpu = query_start_loc[: num_reqs + 1]
    if qsl_gpu is None:
        counts = np.bincount(req_indices_np.astype(np.int64, copy=False), minlength=int(num_reqs))
        cu = np.zeros(int(num_reqs) + 1, dtype=np.int64)
        cu[1:] = np.cumsum(counts)
        qsl_gpu = torch.as_tensor(cu, device=device, dtype=torch.int64)
    compute(int(num_reqs), qsl_gpu, positions_gpu)
    return True


def _sync_seq_lens_to_runner_buffers(runner, seq_lens_np, num_reqs) -> bool:
    import torch

    synced = False
    seq_lens = getattr(runner, "seq_lens", None)
    copy_to_gpu = getattr(seq_lens, "copy_to_gpu", None)
    if callable(copy_to_gpu):
        copy_to_gpu()
        synced = True
    elif isinstance(seq_lens, torch.Tensor):
        values = torch.as_tensor(seq_lens_np[:num_reqs], device=seq_lens.device, dtype=seq_lens.dtype)
        seq_lens[:num_reqs].copy_(values)
        if int(seq_lens.numel()) > num_reqs:
            seq_lens[num_reqs:].fill_(0)
        synced = True
    elif hasattr(seq_lens, "np"):
        seq_lens.np[:num_reqs] = seq_lens_np[:num_reqs]
        synced = True
    optimistic = getattr(runner, "optimistic_seq_lens_cpu", None)
    if isinstance(optimistic, torch.Tensor):
        values = torch.as_tensor(seq_lens_np[:num_reqs], dtype=optimistic.dtype)
        optimistic[:num_reqs].copy_(values)
        if int(optimistic.numel()) > num_reqs:
            optimistic[num_reqs:].fill_(0)
        synced = True
    elif isinstance(optimistic, np.ndarray):
        optimistic[:num_reqs] = seq_lens_np[:num_reqs]
        if optimistic.size > num_reqs:
            optimistic[num_reqs:].fill(0)
        synced = True
    return synced


def make_patched_prepare_inputs(original_prepare_inputs: Callable[..., Any]) -> Callable[..., Any]:
    def _patched_prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        from squeezeattention_ascend.registry import registry

        registry.mark_hit("input_override")
        out = original_prepare_inputs(self, scheduler_output, num_scheduled_tokens)
        try:
            if not _active:
                return out
            _mark_consumed()
            num_reqs = int(getattr(getattr(self, "input_batch", None), "num_reqs", 0))
            total_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0))
            if num_reqs <= 0 or total_tokens <= 0:
                return out
            arange_np = getattr(self, "arange_np", None)
            if arange_np is None:
                arange_np = np.arange(num_reqs, dtype=np.int64)
            req_indices = np.repeat(arange_np[:num_reqs], num_scheduled_tokens)
            positions_np = _runner_positions_np(self, total_tokens)
            slot_positions = build_effective_slot_positions(positions_np, req_indices, _active)
            if slot_positions is not None:
                slot_positions = _clamp_positions_to_capacity(
                    self.input_batch, req_indices, slot_positions, num_reqs,
                )
                if slot_positions is not None:
                    _apply_v1_effective_slot_mapping(self, req_indices, slot_positions, num_reqs)
            seq_lens_np = _runner_seq_lens_np(self)
            applied = False
            for req_idx, override in _active.items():
                row = int(req_idx)
                if row >= num_reqs:
                    continue
                q_len = int(num_scheduled_tokens[row])
                capacity = _row_capacity_tokens(self.input_batch, row)
                new_len = override.effective_base + q_len
                if capacity is not None and capacity > 0:
                    new_len = min(new_len, capacity)
                seq_lens_np[row] = new_len
                applied = True
            if applied:
                if int(seq_lens_np.size) > num_reqs:
                    seq_lens_np[num_reqs:].fill(0)
                _sync_seq_lens_to_runner_buffers(self, seq_lens_np, num_reqs)
            _validate_block_table_bounds(
                self.input_batch, req_indices, seq_lens_np, slot_positions,
                num_reqs, validate_seq_lens=applied,
            )
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "squeeze-ascend input override degraded to native prep: %s: %s",
                type(exc).__name__, exc,
            )
            _mark_consumed()
            return out

    return _patched_prepare_inputs
