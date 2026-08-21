"""S05 — BUG-005: 心跳静默（压缩"没进核心"）验证。

触发条件复刻：跑一个完整 prefill→decode 模拟（kvpress），断言：
- worker proxy 已安装（seam 探针）；
- 每压缩请求至少一条 [kvpress-ascend][CORE] 心跳（进核心代码 + 核心参数）；
- 事件携带 press 名与核心参数。
真机核对：grep -c '[kvpress-ascend][CORE]' 随推理数增长；每推理都出现。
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

    from kvpress_ascend.simulate.debug_runner import _make_scenario
    from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput

    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("kvpress_ascend")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    try:
        _cfg, runner, proxy, _tables = _make_scenario("SnapKV", 0.5, ["req-A"], [2048])
        proxy.execute_model(FakeSchedulerOutput(new=["req-A"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("req-A", 2048)], new=[]))
        events = list(proxy._pending_events)
    finally:
        logger.removeHandler(handler)

    checks: list[str] = []
    details: list[str] = []
    core_lines = [r for r in records if "[kvpress-ascend][CORE]" in r]
    seam_installed = getattr(runner, "_kvpress_ascend_proxy", None) is not None
    checks.append(f"worker runner proxy 已安装（seam 探针）: {seam_installed}")
    checks.append(f"[kvpress-ascend][CORE] 心跳行数: {len(core_lines)}（每压缩请求 ≥1）")
    checks.append(f"压缩事件: {len(events)} 条，press={events[0]['press'] if events else None}，"
                  f"core_params={events[0]['core_params'] if events else None}")
    ok_seam = seam_installed
    ok_core = len(core_lines) >= 1
    ok_params = bool(events) and "ratio=" in events[0]["core_params"]
    status = "PASS" if (ok_seam and ok_core and ok_params) else "FAIL"
    if not ok_core:
        details.append("无 CORE 心跳 → BUG-005（心跳静默），真机上会无法判断压缩是否生效")
    return ScenarioResult(
        scenario_id="s05", title="心跳/seam 有效性", bug_id="BUG-005",
        status=status, checks=checks, details=details,
        real_machine_check=bug("BUG-005")["real_machine_check"],
    )


    import sys
    from pathlib import Path

    resolved = Path(__file__).resolve().parent.parent / path
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
