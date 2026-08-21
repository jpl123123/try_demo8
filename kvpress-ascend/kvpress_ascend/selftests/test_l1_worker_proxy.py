"""L1: worker proxy prefill/decode/multi-request + heartbeat + fail-soft."""

from __future__ import annotations

import logging
import os

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner, _make_scenario
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)


def _make_runner(req_ids, prompt_lens, block_size=16, max_blocks=4096):
    tables = [FakeBlockTable(block_size, len(req_ids), max_blocks)]
    runner = FakeBaseRunner(tables, req_ids)
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = FakeRequest(req_id, plen)
    for i, plen in enumerate(prompt_lens):
        n_blocks = (plen + block_size - 1) // block_size
        tables[0].add_row(list(range(i * 1000 + 1, i * 1000 + 1 + n_blocks)), i)
    return runner, tables


def test_prefill_completion_compresses_once():
    os.environ["kvpress"] = "1"
    runner, tables = _make_runner(["r1"], [2048])
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert len(proxy._pending_events) == 1
    event = proxy._pending_events[0]
    assert event["status"] == "applied"
    assert event["reason"] == "prefill"
    assert len(tables[0].row(0)) < 129
    # no re-compression on later decode steps (non-decoding press)
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2049)], new=[]))
    assert len(proxy._pending_events) == 1


def test_chunked_prefill_no_mid_compression():
    os.environ["kvpress"] = "1"
    runner, tables = _make_runner(["r1"], [4096])
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    for nct in (1000, 2000, 3000):
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", nct)], new=[]))
        assert proxy._pending_events == []
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
    assert len(proxy._pending_events) == 1


def test_min_tokens_gate():
    os.environ["kvpress"] = "1"
    os.environ["KVPRESS_ASCEND_MIN_TOKENS"] = "1024"
    runner, tables = _make_runner(["short"], [512])
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["short"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("short", 512)], new=[]))
    assert proxy._pending_events == []
    assert len(tables[0].row(0)) == 33


def test_multi_request_independent():
    os.environ["kvpress"] = "1"
    runner, _ = _make_runner(["a", "b"], [2048, 4096])
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["a", "b"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("a", 2048), ("b", 1000)], new=[]))
    assert [e["req_id"] for e in proxy._pending_events] == ["a"]
    proxy.execute_model(FakeSchedulerOutput(cached=[("a", 2049), ("b", 4096)], new=[]))
    assert {e["req_id"] for e in proxy._pending_events} == {"a", "b"}


def test_disabled_gate_no_compression():
    os.environ.pop("kvpress", None)
    runner, tables = _make_runner(["r1"], [2048])
    cfg = KVPressAscendConfig.from_env()
    assert cfg.enabled is False
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert proxy._pending_events == []
    assert len(tables[0].row(0)) == 129


def test_core_heartbeat_lines():
    os.environ["kvpress"] = "1"
    os.environ["KVPRESS_ASCEND_LOG_CORE"] = "1"
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("kvpress_ascend")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        _cfg, runner, proxy, _tables = _make_scenario("SnapKV", 0.5, ["req-A"], [2048])
        proxy.execute_model(FakeSchedulerOutput(new=["req-A"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("req-A", 2048)], new=[]))
    finally:
        logger.removeHandler(handler)
    core_lines = [r for r in records if "[kvpress-ascend][CORE]" in r]
    assert len(core_lines) == 1
    assert "press=SnapKV entered compress()" in core_lines[0]
    assert "ratio=0.500" in core_lines[0]


def test_fail_soft_bad_rows():
    os.environ["kvpress"] = "1"
    runner, tables = _make_runner(["r1"], [2048])
    tables[0].num_blocks_per_row[0] = -5  # corrupted count
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    # no crash; compression skipped gracefully
    assert isinstance(proxy._pending_events, list)
