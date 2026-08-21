"""S01 — BUG-001: HCCL watchdog ERR02005（MTP + KV 压缩）防护验证。

触发条件复刻：Qwen3.5-MTP（num_spec_tokens=3）多 KV group（主组 bs=16、
draft 组 bs=8），压缩在 prefill 边界触发。
防护断言：draft 组块行绝不被改写（根因堵死）；主组行按压缩收缩；事件只带 gid 0。
真机核对：Mean acceptance length > 1、无 HCCL watchdog。
"""

from __future__ import annotations

import os

from report import ScenarioResult
from real_bugs import bug


def run() -> ScenarioResult:
    os.environ["kvpress"] = "1"
    os.environ["squeeze"] = "1"
    from kvpress_ascend.envs import KVPressAscendConfig
    from kvpress_ascend.integration.worker_patch import KVPressModelRunner
    from kvpress_ascend.simulate.fake_objects import (
        FakeBlockTable,
        FakeInputBatch,
        FakeMultiGroupBlockTable,
        FakeRequest,
        FakeSchedulerOutput,
    )

    group_sizes = (16, 8)
    tables = [FakeBlockTable(bs, 1, 4096) for bs in group_sizes]
    runner = type("R", (), {})()
    runner.input_batch = FakeInputBatch(FakeMultiGroupBlockTable(tables), ["r1"])
    runner.requests = {"r1": FakeRequest("r1", 4096)}
    runner.cache_config = type("CC", (), {"block_size": 16})()
    runner.kv_cache = {}
    runner._num_layers = 32
    runner._step = 0
    runner.model = type("M", (), {"layers": [None] * 32})()
    runner.sample_tokens = lambda *a, **k: type("Out", (), {})()
    runner.execute_model = lambda scheduler_output, intermediate_tensors=None: None
    runner.num_spec_tokens = 3
    runner.speculative_config = type("SC", (), {"num_speculative_tokens": 3})()
    # 预填块行：主组 256 块（4096/16），draft 组 512 块（4096/8）。
    for gid, table in enumerate(tables):
        table.add_row(list(range(gid * 100000 + 1, gid * 100000 + 1 + 4096 // table.block_size)), 0)

    proxy = KVPressModelRunner(runner, KVPressAscendConfig.from_env())
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))

    events = list(proxy._pending_events)
    checks: list[str] = []
    details: list[str] = []
    if not events:
        return ScenarioResult(
            scenario_id="s01", title="HCCL watchdog ERR02005 防护", bug_id="BUG-001",
            status="FAIL", checks=["压缩未触发（事件为空）"], real_machine_check=bug("BUG-001")["real_machine_check"],
        )
    gids = {g["gid"] for g in events[0]["groups"]}
    draft_row_len = len(tables[1].row(0))
    main_before = len(events[0]["groups"][0]["block_ids_before"])
    main_after = len(events[0]["groups"][0]["block_ids_after"])
    checks.append(f"压缩事件只涉及主组 gid={sorted(gids)}（必须 == [0]）")
    checks.append(f"draft 组行长度 {draft_row_len} == 512（必须原封不动）")
    checks.append(f"主组行 {main_before} -> {main_after}（必须收缩）")
    ok_gids = gids == {0}
    ok_draft = draft_row_len == 512
    ok_main = main_after < main_before
    status = "PASS" if (ok_gids and ok_draft and ok_main) else "FAIL"
    if not ok_gids:
        details.append("draft 组被压缩 → BUG-001 根因复现，禁止上真机")
    if not ok_draft:
        details.append("draft 组行被改写")
    return ScenarioResult(
        scenario_id="s01", title="HCCL watchdog ERR02005 防护", bug_id="BUG-001",
        status=status, checks=checks, details=details,
        real_machine_check=bug("BUG-001")["real_machine_check"],
    )
