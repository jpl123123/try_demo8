"""Effective-input override for the patched ``_prepare_inputs``.

Port of triattention's input patch (mtp-effective-override.md / bug E2):
after the original prep runs, rebuild positions for compressed requests,
recompute the slot mapping (v0.23 Triton kernel path), overwrite seq_lens and
mirror them into the Ascend buffers, clamp positions to the row capacity
(fail-soft, bug E2) and validate warn-only (never raise in production).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from kvpress_ascend.core.overrides import (
    RequestOverride,
    build_effective_slot_positions,
    clamp_seq_len_to_capacity,
    effective_seq_len,
)
from kvpress_ascend.log import logger

# -- module-level active-override state (worker process) -----------------------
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
    """Fail-loud: overrides were armed but the patched prep never consumed them."""
    if _active and not _consumed:
        raise RuntimeError(
            "KVPRESS_ASCEND_OVERRIDES_NOT_CONSUMED: active effective-input "
            "overrides were armed but _prepare_inputs did not apply them"
        )


def _mark_consumed() -> None:
    global _consumed
    _consumed = True


# -- helpers -------------------------------------------------------------------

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
    """min over groups of block_size * row block count (shared-slot mapping)."""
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
    if not capacities:
        return None
    return min(capacities)


def _clamp_positions_to_capacity(
    input_batch: Any,
    req_indices: np.ndarray,
    effective_positions: np.ndarray,
    num_reqs: int,
) -> np.ndarray | None:
    """Shift each over-capacity row's positions down so they stay contiguous
    and in-bounds (bug E2: SLOT_POSITION_OOB must never reach the device).

    Warns once per row (``SLOT_POSITION_OOB_CLAMPED``) and returns the clamped
    array; returns the input unchanged when nothing to do or capacity unknown.
    """
    if effective_positions is None:
        return None
    positions = np.array(effective_positions, dtype=np.int64, copy=True)
    if input_batch is None or req_indices is None or int(req_indices.size) == 0:
        return positions
    warned: set[int] = set()
    for row in np.unique(req_indices.astype(np.int64, copy=False)).tolist():
        row = int(row)
        capacity = _row_capacity_tokens(input_batch, row)
        if capacity is None or capacity <= 0:
            continue
        mask = req_indices.astype(np.int64, copy=False) == row
        count = int(mask.sum())
        if count <= 0:
            continue
        row_positions = positions[mask]
        if int(row_positions.max()) < capacity:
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


def _validate_block_table_bounds(
    input_batch: Any,
    req_indices: np.ndarray,
    seq_lens_np: np.ndarray,
    effective_positions: np.ndarray,
    num_reqs: int,
    validate_seq_lens: bool,
) -> None:
    """Warn-only validator (bug E2: prove OOB in logs, never kill the worker)."""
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


# -- runner buffer accessors (v0.23 layouts, triattention port) -----------------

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


def _apply_v1_effective_slot_mapping(
    runner: Any,
    req_indices_np: np.ndarray,
    slot_positions_np: np.ndarray,
    num_reqs: int,
) -> bool:
    import torch

    block_table = getattr(getattr(runner, "input_batch", None), "block_table", None)
    if block_table is None:
        return False
    compute = getattr(block_table, "compute_slot_mapping", None)
    if not callable(compute):
        return False
    has_commit = callable(getattr(block_table, "commit_slot_mapping", None))
    if has_commit:
        # legacy CPU path (<= v0.18)
        block_table.compute_slot_mapping(req_indices_np, slot_positions_np)
        block_table.commit_slot_mapping(int(slot_positions_np.size))
        return True
    # v0.23 Triton GPU path
    device = _runner_device(runner)
    positions_gpu = torch.as_tensor(slot_positions_np, device=device, dtype=torch.int64)
    query_start_loc = getattr(runner, "query_start_loc", None)
    qsl_gpu = getattr(query_start_loc, "gpu", None)
    if qsl_gpu is None and isinstance(query_start_loc, torch.Tensor):
        qsl_gpu = query_start_loc[: num_reqs + 1]
    if qsl_gpu is None:
        # Reconstruct query_start_loc from token counts.
        counts = np.bincount(req_indices_np.astype(np.int64, copy=False), minlength=int(num_reqs))
        cu = np.zeros(int(num_reqs) + 1, dtype=np.int64)
        cu[1:] = np.cumsum(counts)
        qsl_gpu = torch.as_tensor(cu, device=device, dtype=torch.int64)
    compute(int(num_reqs), qsl_gpu, positions_gpu)
    return True


def _sync_seq_lens_to_runner_buffers(runner: Any, seq_lens_np: np.ndarray, num_reqs: int) -> bool:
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


# -- the patched _prepare_inputs -------------------------------------------------

def make_patched_prepare_inputs(original_prepare_inputs: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an UNBOUND ``_prepare_inputs`` (installed on the runner class)."""

    def _patched_prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        from kvpress_ascend.registry import registry

        registry.mark_hit("input_override")
        try:
            out = original_prepare_inputs(self, scheduler_output, num_scheduled_tokens)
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
                new_len = clamp_seq_len_to_capacity(
                    effective_seq_len(override.effective_base, q_len), capacity
                )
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
            # Fail-soft iron rule (bug E2): any override failure degrades to
            # the ORIGINAL prep result (already computed above); never crash.
            logger.warning(
                "kvpress-ascend input override degraded to native prep: %s: %s",
                type(exc).__name__, exc,
            )
            _mark_consumed()
            return out

    return _patched_prepare_inputs
