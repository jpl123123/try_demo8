"""S06 — BUG-006: 压缩从不触发（真机心跳全 0 / KV usage 98.8%）防护验证。

触发条件复刻（2026-08-21 真机反馈）：worker 的 `requests` 镜像在 base
`_update_states` 期间才填充；proxy 在注册时解析 prefill_len 得到 0 且从不回填
→ 完成/中途触发全部短路 → `step_events=0 completed=0 skipped=0` 永久。
防护断言：注册后懒回填 prefill_len（runner.requests → input_batch.num_prompt_tokens），
压缩事件照常产生，主组行收缩。
真机核对：心跳 completed/step_events 随压缩增长；KV usage 回落；reclaim 日志出现。
"""

from __future__ import annotations

import logging
import os

from report import ScenarioResult
from real_bugs import bug


def run() -> ScenarioResult:
    os.environ["kvpress"] = "1"
    os.environ["KVPRESS_ASCEND_LOG"] = "1"
    os.environ["KVPRESS_ASCEND_LOG_CORE"] = "1"

    from kvpress_ascend.envs import KVPressAscendConfig
    from kvpress_ascend.integration.worker_patch import KVPressModelRunner
    from kvpress_ascend.simulate.debug_runner import FakeBaseRunner
    from kvpress_ascend.simulate.fake_objects import (
        FakeBlockTable,
        FakeRequest,
        FakeSchedulerOutput,
    )

    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("kvpress_ascend")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["chatcmpl-1"])
    tables[0].add_row(list(range(1, 129)), 0)  # 2048-token prompt row
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    try:
        # 真机时序：注册时 runner.requests 尚未填充
        proxy.execute_model(FakeSchedulerOutput(new=["chatcmpl-1"], cached=[]))
        assert proxy.state_store.get("chatcmpl-1").prefill_len == 0
        runner.requests["chatcmpl-1"] = FakeRequest("chatcmpl-1", 2048)
        runner.input_batch.num_prompt_tokens[0] = 2048
        proxy.execute_model(FakeSchedulerOutput(cached=[("chatcmpl-1", 2048)], new=[]))
        events = list(proxy._pending_events)
    finally:
        logger.removeHandler(handler)

    checks: list[str] = []
    details: list[str] = []
    if not events:
        return ScenarioResult(
            scenario_id="s06", title="压缩从不触发（prefill_len 时序）", bug_id="BUG-006",
            status="FAIL", checks=["压缩未触发（事件为空）——F1 根因复现，禁止上真机"],
            real_machine_check=bug("BUG-006")["real_machine_check"],
        )
    applied = [e for e in events if e.get("status") == "applied"]
    row_len = len(tables[0].row(0))
    core_lines = [r for r in records if "[kvpress-ascend][CORE]" in r]
    checks.append(f"压缩事件: {len(applied)} 条 applied（status=applied: {bool(applied)}）")
    checks.append(f"主组行 {128} -> {row_len}（必须收缩: {row_len < 128}）")
    checks.append(f"[kvpress-ascend][CORE] 心跳: {len(core_lines)} 行")
    ok = bool(applied) and row_len < 128 and len(core_lines) >= 1
    if not ok:
        details.append("懒回填未生效 → 真机上仍会 step_events=0 且 KV 98.8%")
    return ScenarioResult(
        scenario_id="s06", title="压缩从不触发（prefill_len 时序）", bug_id="BUG-006",
        status="PASS" if ok else "FAIL", checks=checks, details=details,
        real_machine_check=bug("BUG-006")["real_machine_check"],
    )
