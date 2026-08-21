"""L1: layer hooks + worker proxy (calibration -> prefill drop -> decode drops)."""

from __future__ import annotations

import logging
import os

import torch

from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.layer_hooks import HiddenSimilarityScorer
from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy
from squeezeattention_ascend.simulate.debug_runner import (
    SqueezeFakeBaseRunner,
    _make_scenario,
)
from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)


def _model_with_layers(n: int):
    class Attn(torch.nn.Module):
        def forward(self, x):
            return x * 1.01

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for _ in range(n):
        layer = torch.nn.Module()
        layer.self_attn = Attn()
        model.layers.append(layer)
    return model


def test_hook_install_and_capture():
    scorer = HiddenSimilarityScorer(_model_with_layers(3), 3)
    assert scorer.install() is True
    scorer.arm(["r1"])
    x = torch.randn(8, 4)
    for layer in scorer.model.layers:
        layer.self_attn(x)
    scorer.disarm()
    assert len(scorer.buffers) == 3
    scorer.uninstall()
    assert scorer._installed is False


def test_hook_ignored_when_disarmed():
    scorer = HiddenSimilarityScorer(_model_with_layers(1), 1)
    scorer.install()
    scorer.model.layers[0].self_attn(torch.randn(4, 4))
    assert scorer.buffers == {}
    scorer.uninstall()


def test_hook_arm_clears():
    scorer = HiddenSimilarityScorer(_model_with_layers(1), 1)
    scorer.install()
    scorer.arm(["r1"])
    scorer.model.layers[0].self_attn(torch.randn(4, 4))
    scorer.disarm()
    assert len(scorer.buffers) == 1
    scorer.arm(["r2"])
    assert scorer.buffers == {}
    scorer.uninstall()


def test_hook_slice_failures():
    scorer = HiddenSimilarityScorer(_model_with_layers(2), 2)
    scorer.install()
    scorer.arm(["r1"])
    x = torch.randn(8, 4)
    for layer in scorer.model.layers:
        layer.self_attn(x)
    scorer.disarm()

    class Store:
        def __init__(self):
            self.states = {}

        def get(self, req_id):
            return self.states.get(req_id)

    class Batch:
        query_start_loc = None
        req_id_to_index = {"r1": 0}

    assert scorer.slice_into(Store(), Batch()) is False
    scorer.uninstall()


def test_full_loop_events_and_core_logs():
    os.environ["squeeze"] = "1"
    os.environ["SQZ_ASCEND_LOG_CORE"] = "1"
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("squeezeattention_ascend")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        _cfg, runner, proxy, tables = _make_scenario()
        proxy.execute_model(FakeSchedulerOutput(new=["req-A", "req-B"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("req-A", 2048), ("req-B", 4096)], new=[]))
        for step in range(3, 6):
            proxy.execute_model(FakeSchedulerOutput(
                cached=[("req-A", 2048 + step), ("req-B", 4096 + step)], new=[]))
        events = list(proxy._pending_events)
    finally:
        logger.removeHandler(handler)
    assert len(events) >= 2
    stages = {e["stage"] for e in events}
    assert "prefill" in stages and "decode" in stages
    for event in events:
        assert event["status"] == "applied"
        assert event["core_params"].startswith("ini_size=0.210")
    core_lines = [r for r in records if "[squeeze-ascend][CORE]" in r]
    calibration_lines = [line for line in core_lines if "entered calibration" in line]
    drop_lines = [line for line in core_lines if "entered drop_block_ids" in line]
    assert len(calibration_lines) == 2
    assert len(drop_lines) >= 2
    assert all("ini_size=0.210" in line for line in calibration_lines)
    assert any("global_window=" in line for line in calibration_lines)


def test_spec_kill_switch():
    os.environ["squeeze"] = "1"
    os.environ["SQZ_ASCEND_DISABLE_SPEC"] = "1"
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = SqueezeFakeBaseRunner(tables, ["r1"], [2048], num_layers=32)
    runner.requests["r1"] = FakeRequest("r1", 2048)
    runner.num_spec_tokens = 3
    runner.speculative_config = type("SC", (), {"num_speculative_tokens": 3})()
    tables[0].add_row(list(range(1, 129)), 0)
    cfg = SqueezeConfig.from_env()
    proxy = SqueezeModelRunnerProxy(runner, cfg)
    assert proxy._spec_gate_active() is True
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
    assert proxy._pending_events == []
    assert len(tables[0].row(0)) == 129
