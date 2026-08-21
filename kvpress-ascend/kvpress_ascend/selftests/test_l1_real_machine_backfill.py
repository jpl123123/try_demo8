"""Regression: real-machine feedback 2026-08-21.

On the real worker the runner's ``requests`` mirror is populated by the base
``_update_states`` DURING the first execute — AFTER our proxy registered the
request.  prefill_len was then stuck at 0 and NO compression ever fired
(heartbeat: step_events=0 completed=0 skipped=0, KV usage 98.8%).

Fixes under test: lazy prefill_len backfill, completion re-anchor on the FULL
prompt length after mid-prefill anchors, and seam hit counters.
"""

from __future__ import annotations

import os

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.registry import registry
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)


def _reset_registry():
    for key in list(registry._counters):
        registry._counters.pop(key, None)
    for key in list(registry._hits):
        registry._hits[key] = 0


def test_lazy_prefill_len_backfill():
    """Registration happens BEFORE runner.requests is populated (real order):
    the proxy must backfill prefill_len on later steps and compress."""
    _reset_registry()
    os.environ["kvpress"] = "1"
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["r1"])
    tables[0].add_row(list(range(1, 129)), 0)  # 2048-token prompt row
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)

    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    # first step: prefill_len unresolved -> state holds 0
    assert proxy.state_store.get("r1").prefill_len == 0

    # base _update_states would now populate the request mirror
    runner.requests["r1"] = FakeRequest("r1", 2048)
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert len(proxy._pending_events) == 1
    assert proxy._pending_events[0]["status"] == "applied"
    assert proxy._pending_events[0]["reason"] == "prefill"
    assert len(tables[0].row(0)) < 129


def test_backfill_from_input_batch_mirror():
    """Backfill falls back to input_batch.num_prompt_tokens (real vllm)."""
    _reset_registry()
    os.environ["kvpress"] = "1"
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["r1"])
    tables[0].add_row(list(range(1, 129)), 0)
    # no runner.requests entry at all; only the input-batch mirror
    runner.input_batch.num_prompt_tokens[0] = 2048
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert len(proxy._pending_events) == 1


def test_mid_prefill_anchors_then_completion_reanchors():
    """Progressive mid-prefill anchors + completion re-anchor on the FULL
    prompt (bug G17): cache_len_after at completion ~ ratio * prefill_len."""
    _reset_registry()
    os.environ["kvpress"] = "1"
    os.environ["KVPRESS_ASCEND_MID_PREFILL"] = "1"
    os.environ["KVPRESS_ASCEND_MID_PREFILL_BUDGET"] = "1024"
    os.environ["KVPRESS_ASCEND_MID_PREFILL_REFRESH"] = "1024"
    os.environ["KVPRESS_ASCEND_RATIO"] = "0.5"
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["r1"])
    runner.requests["r1"] = FakeRequest("r1", 4096)
    tables[0].add_row(list(range(1, 257)), 0)  # 4096-token prompt row
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 1024)], new=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
    reasons = [e["reason"] for e in proxy._pending_events]
    assert "mid_prefill" in reasons, reasons
    assert "prefill" in reasons, reasons
    last = proxy._pending_events[-1]
    # Completion re-anchors on the full prompt BUT is clamped to the physical
    # row (which after mid anchors only holds kept + appended tokens), so the
    # cache stays bounded: cache_len_after <= ratio * prefill_len + block.
    assert 0 < last["cache_len_after"] <= 0.55 * 4096 + 32, last["cache_len_after"]
    assert len(tables[0].row(0)) < 259


def test_seam_hit_counters():
    """Every execute_model step must mark the worker_proxy seam (hit>0)."""
    _reset_registry()
    os.environ["kvpress"] = "1"
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["r1"])
    runner.requests["r1"] = FakeRequest("r1", 2048)
    tables[0].add_row(list(range(1, 129)), 0)
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    assert registry.hits("worker_proxy") >= 1
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert registry.hits("worker_proxy") >= 2
