"""Fake vLLM objects for the offline workbench (skill §4.2 L1/L2).

The fakes mirror the vllm-ascend v0.23.0 surface the patches touch:
``BlockTable`` (block_table.np / num_blocks_per_row / add_row / append_row /
compute_slot_mapping), ``MultiGroupBlockTable``, ``NPUInputBatch``,
``SchedulerOutput``, and the scheduler-side ``KVCacheManager``/``BlockPool``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class _NpBuffer:
    """CpuGpuBuffer stand-in: ``.np`` numpy view (+ ``.gpu`` alias for tests)."""

    def __init__(self, np_array):
        self.np = np_array
        self.gpu = np_array


class FakeBlockTable:
    """Mirror of vllm_ascend/worker/block_table.py::BlockTable."""

    def __init__(self, block_size: int, max_num_reqs: int, max_blocks_per_req: int):
        import numpy as np

        self.block_size = int(block_size)
        self.max_num_reqs = int(max_num_reqs)
        self.max_blocks_per_req = int(max_blocks_per_req)
        self.block_table = _NpBuffer(
            np.zeros((self.max_num_reqs, self.max_blocks_per_req), dtype=np.int32)
        )
        self.num_blocks_per_row = np.zeros(self.max_num_reqs, dtype=np.int32)
        self.last_positions = None
        self.block_tables = [self]

    # -- row access ----------------------------------------------------------
    def row(self, row_idx: int):
        count = int(self.num_blocks_per_row[row_idx])
        return self.block_table.np[row_idx, :count].tolist()

    def add_row(self, block_ids, row_idx: int) -> None:
        self.num_blocks_per_row[row_idx] = 0
        self.append_row(block_ids, row_idx)

    def append_row(self, block_ids, row_idx: int) -> None:
        if not block_ids:
            return
        ids = list(block_ids)
        start = int(self.num_blocks_per_row[row_idx])
        width = int(self.block_table.np.shape[1])
        n = min(len(ids), width - start)
        if n > 0:
            self.block_table.np[row_idx, start : start + n] = ids[:n]
        self.num_blocks_per_row[row_idx] += n

    def clear_row(self, row_idx: int) -> None:
        self.num_blocks_per_row[row_idx] = 0

    def compute_slot_mapping(self, num_reqs, query_start_loc, positions):
        self.last_positions = positions


class FakeMultiGroupBlockTable:
    """Mirror of MultiGroupBlockTable: forwards per-group calls."""

    def __init__(self, tables):
        self.block_tables = list(tables)

    def add_row(self, block_ids, row_idx):
        for i, table in enumerate(self.block_tables):
            if i < len(block_ids):
                table.add_row(block_ids[i], row_idx)

    def append_row(self, block_ids, row_idx):
        for i, table in enumerate(self.block_tables):
            if i < len(block_ids):
                table.append_row(block_ids[i], row_idx)

    def compute_slot_mapping(self, num_reqs, query_start_loc, positions):
        for table in self.block_tables:
            table.compute_slot_mapping(num_reqs, query_start_loc, positions)

    def commit_block_table(self, num_reqs):
        for table in self.block_tables:
            table.commit_block_table(num_reqs)


class FakeInputBatch:
    """Mirror of NPUInputBatch fields the patches read."""

    def __init__(self, block_table, req_ids):
        import numpy as np

        self.block_table = block_table
        self.req_ids = list(req_ids)
        self.req_id_to_index = {rid: i for i, rid in enumerate(self.req_ids)}
        self.num_reqs = len(self.req_ids)
        self.num_computed_tokens_cpu = np.zeros(self.num_reqs, dtype=np.int32)
        self.num_prompt_tokens = np.zeros(self.num_reqs, dtype=np.int32)


class FakeRequest:
    """Mirror of the runner's per-request state (prefill_len + progress)."""

    def __init__(self, req_id: str, prefill_len: int):
        self.req_id = req_id
        self.prefill_len = int(prefill_len)
        self.num_computed_tokens = 0
        self.num_prompt_tokens = int(prefill_len)


class FakeSchedulerOutput:
    """SchedulerOutput mirror.

    Fake shape: ``new=[req_id, ...]``, ``cached=[(req_id, nct), ...]``,
    ``finished=[req_id, ...]``; exposes ``num_scheduled_tokens`` and
    ``scheduled_cached_reqs`` (``req_ids`` / ``num_computed_tokens`` /
    ``new_block_ids``) for the real-vllm-shaped code paths.
    """

    def __init__(self, new=None, cached=None, finished=None, total_num_scheduled_tokens=None):
        self.new = list(new or [])
        self.cached = list(cached or [])
        self.finished = list(finished or [])
        self.num_scheduled_tokens = {rid: 1 for rid, _ in self.cached}
        req_ids = [rid for rid, _ in self.cached]
        nct_list = [int(n) for _, n in self.cached]
        self.scheduled_cached_reqs = SimpleNamespace(
            req_ids=req_ids,
            num_computed_tokens=nct_list,
            new_block_ids=[[] for _ in req_ids],
        )
        self.scheduled_new_reqs = []
        self.finished_reqs = list(self.finished)
        self.total_num_scheduled_tokens = (
            int(total_num_scheduled_tokens) if total_num_scheduled_tokens is not None
            else sum(self.num_scheduled_tokens.values())
        )


class FakeBlockPool:
    """Mirror of vllm BlockPool: records freed ids; optional eviction hook."""

    def __init__(self, num_blocks: int = 1000):
        self.num_blocks = int(num_blocks)
        self.freed: list[int] = []

    def free_blocks(self, blocks) -> None:
        for block in blocks:
            bid = getattr(block, "block_id", block)
            self.freed.append(int(bid))


class FakeSingleTypeManager:
    """Mirror of SingleTypeKVCacheManager (scheduler side)."""

    def __init__(self, gid: int, block_pool: FakeBlockPool, block_size: int):
        self.gid = int(gid)
        self.block_pool = block_pool
        self.block_size = int(block_size)
        self.req_to_blocks: dict[str, list[Any]] = {}
        self.num_cached_block: dict[str, int] = {}


class FakeScheduler:
    """Mirror of the vllm V1 Scheduler surface used by the reclaim path."""

    def __init__(self, managers: list[FakeSingleTypeManager]):
        self.kv_cache_managers = list(managers)
        self.kv_cache_manager = SimpleNamespace(
            coordinator=SimpleNamespace(single_type_managers=list(managers))
        )
        self.requests: dict[str, Any] = {}
