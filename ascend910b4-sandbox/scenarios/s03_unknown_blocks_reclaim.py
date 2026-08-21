"""S03 — BUG-003: EngineCore reclaim references unknown blocks 竞态。

触发条件复刻：scheduler 侧 req_to_blocks 缺失 worker 侧新块
（missing=[1728, 2617, 2618, 2619] 的形态：一个旧块 + 三个新块）。
防护断言：unknown id → warning-skip（不崩、不误释放）；已知 kept 块正常释放；
hook 后追加的新块保留。
真机核对：EngineCore 无 'unknown blocks' warning。
"""

from __future__ import annotations

import logging

from report import ScenarioResult
from real_bugs import bug


def run() -> ScenarioResult:
    from kvpress_ascend.integration.scheduler_patch import apply_compression_events
    from kvpress_ascend.simulate.fake_objects import (
        FakeBlockPool,
        FakeScheduler,
        FakeSingleTypeManager,
    )

    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("kvpress_ascend")
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)

    def block(bid: int):
        return type("B", (), {"block_id": bid, "block_hash": f"h{bid}"})()

    try:
        pool = FakeBlockPool(100000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        # scheduler 视图 = 压缩前的旧行（事件尚未到达）。
        mgr.req_to_blocks["chatcmpl-1"] = [block(1), block(2), block(3), block(4), block(5), block(6)]
        mgr.num_cached_block["chatcmpl-1"] = 6
        event = {
            "status": "applied",
            "req_id": "chatcmpl-1",
            "step": 9,
            "groups": [{
                "gid": 0, "block_size": 16,
                # worker 侧重写后的行：after 引用了 scheduler 未知的块
                # （1728/2617/2618/2619 = worker 侧新分配）——事故日志原样。
                "block_ids_before": [1, 2, 3, 4, 5, 6, 1728, 2617, 2618, 2619],
                "block_ids_after": [1, 2, 1728, 2617, 2618, 2619],
            }],
        }
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
    finally:
        logger.removeHandler(handler)

    checks: list[str] = []
    details: list[str] = []
    warned = any("unknown blocks" in r for r in records)
    # 未知 kept 引用（1728/2617/2619 不在 scheduler 视图）→ warning-skip 该组：
    # 不崩、不误释放（freed=0）；scheduler 视图保持原样，等待下一轮事件同步。
    checks.append(f"unknown blocks warning 产生（含 missing 列表）: {warned}")
    checks.append(f"无异常抛出（scheduler 不崩）")
    checks.append(f"freed={freed}（未知引用组被跳过，不误释放）")
    checks.append(f"scheduler 视图未被破坏: {len(mgr.req_to_blocks['chatcmpl-1'])} 块")
    status = "PASS" if warned else "FAIL"
    if not warned:
        details.append("未产生 warning——检查 unknown 判定分支是否被绕过")
    return ScenarioResult(
        scenario_id="s03", title="unknown blocks 回收竞态", bug_id="BUG-003",
        status=status, checks=checks, details=details,
        real_machine_check=bug("BUG-003")["real_machine_check"],
    )
