"""S07 — BUG-007: 双工具同开第二工具静默（默认 compose）防护验证。

触发条件复刻（2026-08-21 真机反馈）：`kvpress=1` + `squeeze=1` 同开但无显式 policy
→ 旧版 owner 仲裁让 squeeze 静默让位，真机只见 kvpress 日志。
防护断言：
1) 双 gate + 无 policy → `compose_default()` 为 True（两包都装）；
2) 双 proxy 链（真机安装序）→ 恰好一次 applied 驱逐，squeeze 只出预算（无重复释放）；
3) 单 proxy 链（只装了一个包）→ 不 defer，照常压缩。
真机核对：两包 `[CORE]` 心跳同时出现；`compose_budget_used` / `compose_deferred_views` 计数增长。
"""

from __future__ import annotations

import os

from report import ScenarioResult
from real_bugs import bug


def run() -> ScenarioResult:
    os.environ["kvpress"] = "1"
    os.environ["squeeze"] = "1"

    import kvpress_ascend
    import squeezeattention_ascend
    from kvpress_ascend.envs import KVPressAscendConfig
    from kvpress_ascend.integration.worker_patch import KVPressModelRunner
    from squeezeattention_ascend.envs import SqueezeConfig
    from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy
    from squeezeattention_ascend.simulate.debug_runner import SqueezeFakeBaseRunner
    from squeezeattention_ascend.simulate.fake_objects import (
        FakeBlockTable,
        FakeRequest,
        FakeSchedulerOutput,
    )

    checks: list[str] = []
    details: list[str] = []

    # 1) 默认 compose 检测
    ok_default = kvpress_ascend.compose_default() is True and squeezeattention_ascend.compose_default() is True
    checks.append(f"双 gate 无 policy -> compose_default=True: {ok_default}")

    # 2) 双 proxy 链（真机安装序：kvpress proxy 外层）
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
    ok_evict = len(applied) == 1
    ok_squeeze_idle = squeeze._pending_events == []
    checks.append(f"双 proxy 链恰好一次驱逐（applied={len(applied)}）: {ok_evict}")
    checks.append(f"squeeze 无重复事件（唯一写者纪律）: {ok_squeeze_idle}")

    # 3) 单 proxy 链不 defer（workbench 场景：两个 gate 都设但只装一个包）
    tables2 = [FakeBlockTable(16, 1, 4096)]
    runner2 = SqueezeFakeBaseRunner(tables2, ["r2"], [2048], num_layers=32)
    runner2.requests["r2"] = FakeRequest("r2", 2048)
    tables2[0].add_row(list(range(1, 129)), 0)
    solo = SqueezeModelRunnerProxy(runner2, SqueezeConfig.from_env())
    assert solo._compose_active() is False
    solo.execute_model(FakeSchedulerOutput(new=["r2"], cached=[]))
    solo.execute_model(FakeSchedulerOutput(cached=[("r2", 2048)], new=[]))
    ok_solo = len(solo._pending_events) >= 1 and len(tables2[0].row(0)) < 129
    checks.append(f"单 proxy 链不 defer（照常压缩）: {ok_solo}")

    status = "PASS" if (ok_default and ok_evict and ok_squeeze_idle and ok_solo) else "FAIL"
    if not ok_default:
        details.append("compose_default 检测失败 → 真机上第二工具仍会静默")
    if not (ok_evict and ok_squeeze_idle):
        details.append("双 proxy 链驱逐次数/写者纪律被破坏 → 重复释放风险")
    return ScenarioResult(
        scenario_id="s07", title="双工具默认 compose（无静默让位）", bug_id="BUG-007",
        status=status, checks=checks, details=details,
        real_machine_check=bug("BUG-007")["real_machine_check"],
    )
