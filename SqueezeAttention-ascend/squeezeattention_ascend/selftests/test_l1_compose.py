"""L1: compose mode — squeeze decides budgets, kvpress performs the ONE
physical eviction (skill §2.3d / §5.5; no double free)."""

from __future__ import annotations

import os

from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy
from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)

try:
    from kvpress_ascend.envs import KVPressAscendConfig
    from kvpress_ascend.integration.worker_patch import KVPressModelRunner

    _HAS_KVPRESS = True
except ImportError:  # pragma: no cover
    _HAS_KVPRESS = False


def _make_runner(req_ids=("r1",), prompt_lens=(2048,), block_size=16):
    from squeezeattention_ascend.simulate.debug_runner import SqueezeFakeBaseRunner

    tables = [FakeBlockTable(block_size, len(req_ids), 4096)]
    runner = SqueezeFakeBaseRunner(tables, list(req_ids), list(prompt_lens), num_layers=32)
    for i, (req_id, plen) in enumerate(zip(req_ids, prompt_lens)):
        runner.requests[req_id] = FakeRequest(req_id, plen)
        n_blocks = (int(plen) + block_size - 1) // block_size
        tables[0].add_row(list(range(i * 1000 + 1, i * 1000 + 1 + n_blocks)), i)
    return runner, tables


def _set_compose_envs():
    os.environ["kvpress"] = "1"
    os.environ["squeeze"] = "1"
    os.environ["KVPRESS_ASCEND_POLICY"] = "compose"
    os.environ["SQZ_ASCEND_POLICY"] = "compose"
    os.environ["KVPRESS_ASCEND_PRESS"] = "SnapKV"
    os.environ["KVPRESS_ASCEND_RATIO"] = "0.5"


def test_compose_single_eviction():
    """Real-machine install order: kvpress patch first -> kvpress runner proxy
    OUTER (its pass runs first, before squeeze publishes) -> the completion
    compression defers one step (compose_wait_budget) and the G20 re-check
    fires next step with the budget available.  Exactly ONE eviction."""
    if not _HAS_KVPRESS:
        return
    _set_compose_envs()

    runner, tables = _make_runner()
    squeeze = SqueezeModelRunnerProxy(runner, SqueezeConfig.from_env())
    proxy = KVPressModelRunner(squeeze, KVPressAscendConfig.from_env())  # kvpress outer

    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2049)], new=[]))

    events = list(proxy._pending_events)  # kvpress owns the single eviction
    applied = [e for e in events if e.get("status") == "applied"]
    assert len(applied) == 1, f"expected exactly one eviction, got {len(applied)}"
    assert applied[0]["press"] == "SnapKV"
    assert len(tables[0].row(0)) < 129
    # Bridge published by squeeze and consumed by kvpress.
    from kvpress_ascend.registry import registry as kvpress_registry

    assert kvpress_registry.counter("compose_budget_used") >= 1
    # Squeeze produced no duplicate events (single eviction discipline).
    assert squeeze._pending_events == []


def test_compose_reverse_order_same_step():
    """Reverse install order: squeeze proxy OUTER -> publishes before kvpress
    passes -> the budget is available in the SAME completion step."""
    if not _HAS_KVPRESS:
        return
    _set_compose_envs()

    runner, tables = _make_runner()
    kvpress = KVPressModelRunner(runner, KVPressAscendConfig.from_env())
    proxy = SqueezeModelRunnerProxy(kvpress, SqueezeConfig.from_env())  # squeeze outer

    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))

    applied = [e for e in kvpress._pending_events if e.get("status") == "applied"]
    assert len(applied) == 1
    assert len(tables[0].row(0)) < 129
    assert proxy._pending_events == []


def test_default_compose_with_mid_prefill():
    """v0.3.1 (bug F4): both gates on WITHOUT policies -> default compose.
    Mid-prefill anchors proceed with kvpress's own ratio; the completion
    compression waits one step for the squeeze budget (compose_wait_budget)
    then applies it.  Exactly one physical eviction per trigger, no
    double-free from the squeeze side."""
    if not _HAS_KVPRESS:
        return
    for key in list(os.environ):
        if key.startswith(("KVPRESS_ASCEND_", "SQZ_ASCEND_")) or key in ("kvpress", "squeeze"):
            os.environ.pop(key, None)
    os.environ["kvpress"] = "1"
    os.environ["squeeze"] = "1"
    os.environ["KVPRESS_ASCEND_PRESS"] = "SnapKV"
    os.environ["KVPRESS_ASCEND_RATIO"] = "0.5"
    os.environ["KVPRESS_ASCEND_MID_PREFILL"] = "1"
    os.environ["KVPRESS_ASCEND_MID_PREFILL_BUDGET"] = "1024"
    os.environ["KVPRESS_ASCEND_MID_PREFILL_REFRESH"] = "1024"

    runner, tables = _make_runner(prompt_lens=(4096,))
    squeeze = SqueezeModelRunnerProxy(runner, SqueezeConfig.from_env())
    proxy = KVPressModelRunner(squeeze, KVPressAscendConfig.from_env())  # real order: kvpress outer

    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 1024)], new=[]))   # mid anchor
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))   # mid anchor
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))   # completion (deferred)
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4097)], new=[]))   # completion w/ budget

    applied = [e for e in proxy._pending_events if e.get("status") == "applied"]
    reasons = [e["reason"] for e in applied]
    assert "mid_prefill" in reasons, reasons
    assert "prefill" in reasons, reasons
    # squeeze never evicts in compose mode (no double free)
    assert squeeze._pending_events == []
    from kvpress_ascend.registry import registry as kvpress_registry

    assert kvpress_registry.counter("compose_budget_used") >= 1
    assert len(tables[0].row(0)) < 257
