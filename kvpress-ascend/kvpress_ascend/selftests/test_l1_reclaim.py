"""L1: scheduler reclaim + block-table rewrite fail-soft."""

from __future__ import annotations

from kvpress_ascend.integration.scheduler_patch import apply_compression_events
from kvpress_ascend.integration.worker_patch import _rewrite_row, _row_block_ids
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeBlockTable,
    FakeScheduler,
    FakeSingleTypeManager,
)


def _block(bid):
    return type("B", (), {"block_id": bid, "block_hash": f"h{bid}"})()


def _manager(before, pool=None):
    pool = pool or FakeBlockPool(1000)
    mgr = FakeSingleTypeManager(0, pool, 16)
    mgr.req_to_blocks["r1"] = [_block(b) for b in before]
    mgr.num_cached_block["r1"] = len(before)
    return mgr, pool


def _event(groups):
    return {
        "status": "applied", "req_id": "r1", "step": 1, "cache_len_after": 48,
        "prefill_len": 2048, "num_computed_tokens": 2048, "groups": groups,
    }


def test_free_accounting():
    mgr, pool = _manager([1, 2, 3, 4, 5, 6])
    event = _event([{"gid": 0, "block_size": 16, "block_ids_before": [1, 2, 3, 4, 5, 6],
                     "block_ids_after": [1, 2, 6]}])
    freed = apply_compression_events(FakeScheduler([mgr]), [event])
    assert freed == 3
    assert sorted(pool.freed) == [3, 4, 5]
    assert [b.block_id for b in mgr.req_to_blocks["r1"]] == [1, 2, 6]


def test_new_blocks_after_hook_preserved():
    mgr, pool = _manager([1, 2, 3, 4, 50, 51])
    event = _event([{"gid": 0, "block_size": 16, "block_ids_before": [1, 2, 3, 4],
                     "block_ids_after": [1, 2]}])
    freed = apply_compression_events(FakeScheduler([mgr]), [event])
    assert freed == 2
    assert [b.block_id for b in mgr.req_to_blocks["r1"]] == [1, 2, 50, 51]


def test_duplicate_rejected():
    mgr, _ = _manager([1, 2, 3, 4])
    event = _event([{"gid": 0, "block_size": 16, "block_ids_before": [1, 2, 3, 4],
                     "block_ids_after": [1, 1]}])
    try:
        apply_compression_events(FakeScheduler([mgr]), [event])
        raise AssertionError("duplicates accepted")
    except ValueError:
        pass


def test_unknown_skipped():
    mgr, pool = _manager([1, 2, 3, 4])
    event = _event([{"gid": 0, "block_size": 16, "block_ids_before": [1, 2, 3, 4],
                     "block_ids_after": [1, 99]}])
    freed = apply_compression_events(FakeScheduler([mgr]), [event])
    assert freed == 0
    assert pool.freed == []


def test_rewrite_row_roundtrip():
    table = FakeBlockTable(16, 1, 128)
    table.add_row(list(range(10, 20)), 0)
    assert _rewrite_row(table, 0, [10, 11, 12]) is True
    assert _row_block_ids(table, 0) == [10, 11, 12]
    assert int(table.num_blocks_per_row[0]) == 3


def test_rewrite_row_failure_soft():
    table = FakeBlockTable(16, 1, 128)

    class Bad(FakeBlockTable):
        def add_row(self, block_ids, row_idx):
            raise RuntimeError("boom")

    bad = Bad(16, 1, 128)
    assert _rewrite_row(bad, 0, [1, 2]) is False
    assert _row_block_ids(table, 0) == []


def test_row_read_missing_buffer():
    table = FakeBlockTable(16, 1, 128)
    table.block_table = None
    assert _row_block_ids(table, 0) == []
