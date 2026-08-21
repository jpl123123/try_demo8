"""Regression: real-machine feedback 2026-08-21 (squeeze side).

Same lazy prefill_len backfill as kvpress-ascend; the squeeze proxy must
calibrate + drop even when the runner's request mirrors are populated after
registration.
"""

from __future__ import annotations

import os

from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy
from squeezeattention_ascend.simulate.debug_runner import SqueezeFakeBaseRunner
from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)


def test_squeeze_lazy_prefill_len_backfill():
    os.environ["squeeze"] = "1"
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = SqueezeFakeBaseRunner(tables, ["r1"], [0], num_layers=32)
    tables[0].add_row(list(range(1, 129)), 0)
    cfg = SqueezeConfig.from_env()
    proxy = SqueezeModelRunnerProxy(runner, cfg)
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    # base _update_states populates the mirrors after the first step
    runner.requests["r1"] = FakeRequest("r1", 2048)
    runner.input_batch.num_prompt_tokens[0] = 2048
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert len(proxy._pending_events) >= 1
    assert proxy._pending_events[0]["status"] == "applied"
    assert len(tables[0].row(0)) < 129
