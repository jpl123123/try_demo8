"""Squeeze fake base runner + scenario factory.

``SqueezeFakeBaseRunner.execute_model`` additionally simulates the model
forward for NEW requests: every decoder layer's ``self_attn`` runs over the
concatenated batch hidden states while the layer hooks are armed, producing
per-layer cos-sim buffers in batch order (mirroring the real TND flow).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
)


class _FakeSelfAttn(nn.Module):
    def forward(self, x):
        return x * 1.01  # tiny perturbation -> cos-sim slightly below 1


def build_fake_model(num_layers: int) -> nn.Module:
    model = nn.Module()
    model.layers = nn.ModuleList()
    for _ in range(num_layers):
        layer = nn.Module()
        layer.self_attn = _FakeSelfAttn()
        model.layers.append(layer)
    return model


class FakeBaseRunner:
    """Plain fake runner (no model forward) — workbench spec-gate tests."""

    def __init__(self, tables: list[FakeBlockTable], req_ids: list[str]):
        self.input_batch = FakeInputBatch(
            FakeMultiGroupBlockTable(tables), list(req_ids), [0] * len(req_ids)
        )
        self.requests: dict[str, Any] = {}
        self._step = 0
        self._block_counter = 1_000_000  # avoid collisions with prefill rows
        self.device = "cpu"
        self._num_layers = 0
        self.model = None

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._step += 1
        for req_id, nct in getattr(scheduler_output, "cached", []) or []:
            idx = self.input_batch.req_id_to_index.get(req_id)
            if idx is None:
                continue
            self._block_counter += 1
            self.input_batch.block_table.block_tables[0].append_row([self._block_counter], idx)
        for req_id, nct in getattr(scheduler_output, "cached", []) or []:
            idx = self.input_batch.req_id_to_index.get(req_id)
            if idx is None:
                continue
            self.input_batch.num_computed_tokens_cpu[idx] = int(nct)
        return None

    def sample_tokens(self, *args, **kwargs):
        return None


class SqueezeFakeBaseRunner(FakeBaseRunner):
    """Fake NPUModelRunner with a tiny model the layer hooks can capture."""

    def __init__(self, tables: list[FakeBlockTable], req_ids: list[str],
                 prompt_lens: list[int], num_layers: int = 32):
        super().__init__(tables, req_ids)
        self.input_batch = FakeInputBatch(
            FakeMultiGroupBlockTable(tables), list(req_ids), list(prompt_lens)
        )
        self._num_layers = int(num_layers)
        self.model = build_fake_model(self._num_layers)
        self._prompt_lens = {rid: int(plen) for rid, plen in zip(req_ids, prompt_lens)}

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        super().execute_model(scheduler_output, intermediate_tensors)
        # Simulate the model forward for NEW requests (prefill) so the layer
        # hooks capture per-layer cos-sim (batch order == query_start_loc).
        new_reqs = list(getattr(scheduler_output, "new", []) or [])
        if new_reqs:
            total = sum(self._prompt_lens.get(rid, 0) for rid in new_reqs)
            if total > 0:
                hidden = torch.randn(total, 16)
                for layer in self.model.layers:
                    layer.self_attn(hidden)
        return None


def _make_scenario():
    """Default scenario for the workbench full-loop test:
    (cfg, runner, proxy, tables) with req-A (2048) and req-B (4096)."""
    from squeezeattention_ascend.envs import SqueezeConfig
    from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy

    req_ids = ["req-A", "req-B"]
    prompt_lens = [2048, 4096]
    tables = [FakeBlockTable(16, len(req_ids), 4096)]
    runner = SqueezeFakeBaseRunner(tables, req_ids, prompt_lens, num_layers=32)
    for i, (req_id, plen) in enumerate(zip(req_ids, prompt_lens)):
        runner.requests[req_id] = type(
            "Req", (), {"req_id": req_id, "prefill_len": int(plen), "num_prompt_tokens": int(plen)}
        )()
        n_blocks = (int(plen) + 15) // 16
        tables[0].add_row(list(range(1000 * int(plen) + 1, 1000 * int(plen) + 1 + n_blocks)), i)
    cfg = SqueezeConfig.from_env()
    proxy = SqueezeModelRunnerProxy(runner, cfg)
    return cfg, runner, proxy, tables
