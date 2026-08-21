"""Real-machine feedback regression (2026-08-21, bug-catalog F1-F4).

F1: on the real worker the runner's ``requests`` mirror is populated by the
    base ``_update_states`` DURING the first execute — AFTER our proxy
    registered the request.  Registration-time ``prefill_len`` resolution
    returned 0 and was never re-attempted -> EVERY completion/mid trigger
    short-circuited -> compression NEVER fired (real symptom:
    ``step_events=0 completed=0 skipped=0`` with GPU KV usage 98.8%).
F2: seam hit counters were never wired (``hit=0`` despite ``seams=3/3``).
F3: completion re-anchor must clamp to the PHYSICAL row capacity (after mid
    anchors the row only holds kept+appended tokens, not the full prompt).
F4: both gates exported without policies -> DEFAULT compose (no silent
    deferral of the second tool); single-proxy chains must NOT defer.

Env isolation: the runner clears every package env before each test, so each
test sets its own knobs explicitly (class-level autouse fixtures with ``self``
are unsupported by the shim — module-level only).

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import os

import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner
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


def _enable_kvpress():
    os.environ["kvpress"] = "1"


@pytest.mark.scheduling
class TestF1LazyPrefillLenBackfill:
    def test_registration_before_requests_populated(self):
        """Real order: registration happens BEFORE runner.requests exists."""
        _enable_kvpress()
        tables = [FakeBlockTable(16, 1, 4096)]
        runner = FakeBaseRunner(tables, ["r1"])
        tables[0].add_row(list(range(1, 129)), 0)  # 2048-token row
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        assert proxy.state_store.get("r1").prefill_len == 0
        # base _update_states would now populate the mirror
        runner.requests["r1"] = FakeRequest("r1", 2048)
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) == 1
        assert proxy._pending_events[0]["status"] == "applied"
        assert len(tables[0].row(0)) < 129

    def test_backfill_from_input_batch_mirror(self):
        _enable_kvpress()
        tables = [FakeBlockTable(16, 1, 4096)]
        runner = FakeBaseRunner(tables, ["r1"])
        tables[0].add_row(list(range(1, 129)), 0)
        runner.input_batch.num_prompt_tokens[0] = 2048  # no runner.requests at all
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) == 1


@pytest.mark.scheduling
class TestF2SeamHitCounters:
    def test_worker_proxy_hit_increments(self):
        from kvpress_ascend.registry import registry

        _enable_kvpress()
        before = registry.hits("worker_proxy")
        runner, _ = _make_runner(["r1"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        assert registry.hits("worker_proxy") > before


@pytest.mark.scheduling
class TestF3CompletionReanchorClamp:
    def test_completion_after_mid_anchors(self):
        _enable_kvpress()
        os.environ["KVPRESS_ASCEND_MID_PREFILL"] = "1"
        os.environ["KVPRESS_ASCEND_MID_PREFILL_BUDGET"] = "1024"
        os.environ["KVPRESS_ASCEND_MID_PREFILL_REFRESH"] = "1024"
        os.environ["KVPRESS_ASCEND_RATIO"] = "0.5"
        runner, tables = _make_runner(["r1"], [4096])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 1024)], new=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        reasons = [e["reason"] for e in proxy._pending_events]
        assert "mid_prefill" in reasons
        assert "prefill" in reasons
        last = proxy._pending_events[-1]
        # physical-capacity clamp keeps the cache bounded
        assert 0 < last["cache_len_after"] <= 0.55 * 4096 + 32


@pytest.mark.scheduling
class TestF4DefaultCompose:
    def _both_gates(self):
        os.environ["kvpress"] = "1"
        os.environ["squeeze"] = "1"

    def test_compose_default_detection(self):
        import kvpress_ascend
        import squeezeattention_ascend

        self._both_gates()
        assert kvpress_ascend.compose_default() is True
        assert squeezeattention_ascend.compose_default() is True
        os.environ["KVPRESS_ASCEND_POLICY"] = "primary"
        assert kvpress_ascend.compose_default() is False

    def test_single_proxy_chain_does_not_defer(self):
        """Both gates set but only the kvpress proxy installed: compression
        must proceed (the compose deferral requires the partner proxy)."""
        self._both_gates()
        runner, tables = _make_runner(["r1"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._compose_active() is False
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) == 1
        assert len(tables[0].row(0)) < 129

    def test_both_proxies_single_eviction(self):
        """Real install order (kvpress proxy outer): compose -> exactly one
        applied eviction, squeeze publishes budgets only."""
        from squeezeattention_ascend.envs import SqueezeConfig
        from squeezeattention_ascend.integration.worker_patch import (
            SqueezeModelRunnerProxy,
        )
        from squeezeattention_ascend.simulate.debug_runner import (
            SqueezeFakeBaseRunner,
        )

        self._both_gates()
        tables = [FakeBlockTable(16, 1, 4096)]
        runner = SqueezeFakeBaseRunner(tables, ["r1"], [2048], num_layers=32)
        runner.requests["r1"] = FakeRequest("r1", 2048)
        tables[0].add_row(list(range(1, 129)), 0)
        squeeze = SqueezeModelRunnerProxy(runner, SqueezeConfig.from_env())
        proxy = KVPressModelRunner(squeeze, KVPressAscendConfig.from_env())
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2049)], new=[]))
        applied = [e for e in proxy._pending_events if e.get("status") == "applied"]
        assert len(applied) == 1  # exactly one eviction
        assert squeeze._pending_events == []  # squeeze never double-frees
        assert len(tables[0].row(0)) < 129

    def test_squeeze_single_proxy_does_not_defer(self):
        """Both gates set but only the squeeze proxy installed: drops proceed."""
        from squeezeattention_ascend.envs import SqueezeConfig
        from squeezeattention_ascend.integration.worker_patch import (
            SqueezeModelRunnerProxy,
        )
        from squeezeattention_ascend.simulate.debug_runner import (
            SqueezeFakeBaseRunner,
        )

        self._both_gates()
        tables = [FakeBlockTable(16, 1, 4096)]
        runner = SqueezeFakeBaseRunner(tables, ["r1"], [2048], num_layers=32)
        runner.requests["r1"] = FakeRequest("r1", 2048)
        tables[0].add_row(list(range(1, 129)), 0)
        cfg = SqueezeConfig.from_env()
        proxy = SqueezeModelRunnerProxy(runner, cfg)
        assert proxy._compose_active() is False
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) >= 1
        assert len(tables[0].row(0)) < 129
