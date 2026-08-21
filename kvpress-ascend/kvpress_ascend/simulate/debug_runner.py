"""Fake base runner + scenario factory for the offline workbench.

``FakeBaseRunner.execute_model`` appends one decode block per cached request
(as engine-core would) and mirrors ``num_computed_tokens_cpu`` (sample_tokens
timing — skill §4.4).
"""

from __future__ import annotations

from typing import Any

from kvpress_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
)


class FakeBaseRunner:
    """Stand-in for NPUModelRunner: block growth + request mirrors."""

    def __init__(self, tables: list[FakeBlockTable], req_ids: list[str]):
        self.input_batch = FakeInputBatch(FakeMultiGroupBlockTable(tables), list(req_ids))
        self.requests: dict[str, Any] = {}
        self._step = 0
        self._block_counter = 1000  # small ids: the L2 fake cache is bounded (bug G24)
        self.device = "cpu"

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._step += 1
        for req_id, nct in getattr(scheduler_output, "cached", []) or []:
            idx = self.input_batch.req_id_to_index.get(req_id)
            if idx is None:
                continue
            table = self.input_batch.block_table.block_tables[0]
            self._block_counter += 1
            table.append_row([self._block_counter], idx)
        for req_id, nct in getattr(scheduler_output, "cached", []) or []:
            idx = self.input_batch.req_id_to_index.get(req_id)
            if idx is None:
                continue
            self.input_batch.num_computed_tokens_cpu[idx] = int(nct)
        return None

    def sample_tokens(self, *args, **kwargs):
        return None


def _make_scenario(press_name: str, ratio: float, req_ids: list[str],
                   prompt_lens: list[int], block_size: int = 16):
    """Build (cfg, runner, proxy, tables) for one kvpress scenario."""
    from kvpress_ascend.envs import KVPressAscendConfig
    from kvpress_ascend.integration.worker_patch import KVPressModelRunner

    tables = [FakeBlockTable(block_size, len(req_ids), 4096)]
    runner = FakeBaseRunner(tables, req_ids)
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = type(
            "Req", (), {"req_id": req_id, "prefill_len": int(plen), "num_prompt_tokens": int(plen)}
        )()
        n_blocks = (int(plen) + block_size - 1) // block_size
        tables[0].add_row(list(range(1000 * int(plen) + 1, 1000 * int(plen) + 1 + n_blocks)), len(runner.requests) - 1)
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    return cfg, runner, proxy, tables
