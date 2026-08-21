"""Scheduling coverage: MTP draft-group protection (real-machine incident).

Fidelity: L1.

Real-machine incident (kvpress-ascend on Qwen3.5-MTP): rewriting/freeing the
DRAFT KV group's block rows broke draft KV reads -> 0% MTP acceptance, and
the effective-input override then produced SLOT_POSITION_OOB (max_pos=6916 >
capacity=6912) which the strict validator raised, killing every worker.

Fixes under test:
- under speculative decoding only the main group (gid 0 by default,
  ``*_SPEC_COMPRESS_GIDS`` override) may be compressed/dropped; draft-group
  rows stay untouched;
- effective positions are clamped to the row capacity instead of raising
  (fail-soft), with a one-time warning per row.
"""

from __future__ import annotations

import numpy as np
import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.input_override import (
    _clamp_positions_to_capacity,
    _validate_block_table_bounds,
)
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)
from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy


@pytest.fixture(autouse=True)
def _enable_tools(monkeypatch):
    monkeypatch.setenv("kvpress", "1")
    monkeypatch.setenv("squeeze", "1")


def _multi_group_runner(req_ids=("r1",), prompt_lens=(4096,), group_sizes=(16, 8), spec_tokens=3):
    tables = [FakeBlockTable(bs, len(req_ids), 4096) for bs in group_sizes]
    runner = type("R", (), {})()
    runner.input_batch = FakeInputBatch(FakeMultiGroupBlockTable(tables), list(req_ids))
    runner.requests = {}
    runner.cache_config = type("CC", (), {"block_size": group_sizes[0]})()
    runner.kv_cache = {}
    runner._num_layers = 32
    runner._step = 0
    runner.model = type("M", (), {"layers": [None] * 32})()
    runner.sample_tokens = lambda *a, **k: type("Out", (), {})()
    runner.execute_model = lambda scheduler_output, intermediate_tensors=None: None
    if spec_tokens > 0:
        runner.num_spec_tokens = spec_tokens
        runner.speculative_config = type("SC", (), {"num_speculative_tokens": spec_tokens})()
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = FakeRequest(req_id, plen)
    for i, plen in enumerate(prompt_lens):
        for gid, table in enumerate(tables):
            n_blocks = (plen + table.block_size - 1) // table.block_size
            table.add_row(list(range(i * 1000 + gid * 100000 + 1, i * 1000 + gid * 100000 + 1 + n_blocks)), i)
    return runner, tables


@pytest.mark.scheduling
class TestMtpDraftGroupProtection:
    def test_kvpress_compresses_only_main_group_under_spec(self):
        runner, tables = _multi_group_runner(spec_tokens=3)
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._spec_decode_active is True
        assert proxy._compressible_gids(2) == {0}
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        events = proxy._pending_events
        assert len(events) == 1
        gids = {g["gid"] for g in events[0]["groups"]}
        assert gids == {0}, f"draft group must never be compressed: {gids}"
        # Main group row shrank; draft group row untouched (512 blocks = 4096/8).
        assert len(tables[0].row(0)) < len(events[0]["groups"][0]["block_ids_before"])
        assert len(tables[1].row(0)) == 512

    def test_kvpress_compresses_all_groups_without_spec(self):
        runner, tables = _multi_group_runner(spec_tokens=0)
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._spec_decode_active is False
        assert proxy._compressible_gids(2) == {0, 1}
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        events = proxy._pending_events
        assert len(events) == 1
        assert {g["gid"] for g in events[0]["groups"]} == {0, 1}

    def test_kvpress_compressible_gids_env_override(self, monkeypatch):
        monkeypatch.setenv("KVPRESS_ASCEND_SPEC_COMPRESS_GIDS", "0,1")
        runner, _tables = _multi_group_runner(spec_tokens=3)
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._compressible_gids(3) == {0, 1}

    def test_squeeze_drops_only_main_group_under_spec(self):
        runner, tables = _multi_group_runner(spec_tokens=3)
        cfg = SqueezeConfig.from_env()
        proxy = SqueezeModelRunnerProxy(runner, cfg)
        assert proxy._compressible_gids(2) == {0}
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        events = proxy._pending_events
        assert len(events) >= 1
        for event in events:
            assert {g["gid"] for g in event["groups"]} == {0}
        assert len(tables[1].row(0)) == 512  # draft row untouched


class _NpBuffer:
    def __init__(self, data):
        self.np = data


class _TinyBlockTable:
    def __init__(self, block_size, blocks):
        self.block_size = block_size
        self.blocks = blocks
        self.num_blocks_per_row = np.array([blocks], dtype=np.int32)
        self.block_table = _NpBuffer(np.zeros((1, blocks), dtype=np.int32))


class _TinyInputBatch:
    def __init__(self, capacity_tokens):
        self.block_table = type("M", (), {"block_tables": [_TinyBlockTable(16, capacity_tokens // 16)]})()
        self.num_reqs = 1


@pytest.mark.scheduling
class TestOobClampFailSoft:
    def test_clamp_shifts_base_into_capacity(self, caplog):
        """max_pos 6916 vs capacity 6912: base shifted so positions fit."""
        batch = _TinyInputBatch(6912)
        positions = np.array([6913, 6914, 6915, 6916], dtype=np.int64)  # eff=6913 + 4 tokens
        req_indices = np.zeros(4, dtype=np.int64)
        with caplog.at_level("WARNING", logger="kvpress_ascend"):
            clamped = _clamp_positions_to_capacity(
                input_batch=batch, req_indices=req_indices,
                effective_positions=positions, num_reqs=1,
            )
        assert clamped is not None
        assert int(clamped.max()) < 6912
        # Contiguity preserved: base = capacity - token_count.
        assert list(clamped) == [6908, 6909, 6910, 6911]
        assert any("SLOT_POSITION_OOB_CLAMPED" in r.message for r in caplog.records)

    def test_clamp_keeps_inbounds_positions_unchanged(self):
        batch = _TinyInputBatch(6912)
        positions = np.array([100, 101, 102], dtype=np.int64)
        req_indices = np.zeros(3, dtype=np.int64)
        clamped = _clamp_positions_to_capacity(
            input_batch=batch, req_indices=req_indices,
            effective_positions=positions, num_reqs=1,
        )
        assert list(clamped) == [100, 101, 102]

    def test_validate_probe_never_raises_on_oob(self, caplog):
        """The probe is warn-only; the clamp already ran upstream."""
        batch = _TinyInputBatch(6912)
        positions = np.array([6913, 6914, 6915, 6916], dtype=np.int64)
        req_indices = np.zeros(4, dtype=np.int64)
        seq_lens = np.array([6916], dtype=np.int64)
        with caplog.at_level("WARNING", logger="kvpress_ascend"):
            _validate_block_table_bounds(
                input_batch=batch, req_indices=req_indices,
                seq_lens_np=seq_lens, effective_positions=positions,
                num_reqs=1, validate_seq_lens=True,
            )
        assert any("SLOT_POSITION_OOB_PROBE" in r.message for r in caplog.records)

    def test_clamp_no_capacity_is_passthrough(self):
        positions = np.array([1, 2, 3], dtype=np.int64)
        clamped = _clamp_positions_to_capacity(
            input_batch=None, req_indices=np.zeros(3, dtype=np.int64),
            effective_positions=positions, num_reqs=1,
        )
        assert list(clamped) == [1, 2, 3]
