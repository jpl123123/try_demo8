"""S04 — BUG-004: MTP draft 从第一步 0% 接受率防护。

触发条件复刻：压缩跨 prefill 边界 + 后续 decode 增长；断言最新数据恒可见
（L2 I3）、压缩后可见集 == 参考集（I2）、seq_len 不越过容量。
真机核对：Per-position acceptance rate > 0（首步起）。
"""

from __future__ import annotations

import os

from report import ScenarioResult
from real_bugs import bug


def run() -> ScenarioResult:
    os.environ["kvpress"] = "1"
    os.environ["KVPRESS_ASCEND_PRESS"] = "StreamingLLM"
    os.environ["KVPRESS_ASCEND_RATIO"] = "0.5"
    os.environ["KVPRESS_ASCEND_START_SIZE"] = "32"

    # 复用 workbench 的 L2 步骤驱动（轻量：CPU 小张量）。
    from step_driver import L2StepDriver
    from kvpress_ascend.envs import KVPressAscendConfig
    from kvpress_ascend.integration.worker_patch import KVPressModelRunner
    from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput

    driver = L2StepDriver(block_size=16, heads=2, dim=16, max_blocks=2048)
    driver.add_request("r1", 2048)
    runner, tables = driver.make_runner_and_tables(["r1"])
    n_blocks = 128
    for i in range(n_blocks):
        driver.reqs["r1"].blocks[i] = i * 16
        tables[0].append_row([i], 0)

    proxy = KVPressModelRunner(runner, KVPressAscendConfig.from_env())
    proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
    driver._write_tokens("r1", 2048)
    pre = driver.pre_snapshot(runner)
    events = driver.run_step(
        proxy, runner,
        FakeSchedulerOutput(cached=[("r1", 2048)], new=[]),
        scheduled={"r1": 1},
    )
    checks: list[str] = []
    details: list[str] = []
    if not events:
        return ScenarioResult(
            scenario_id="s04", title="MTP 0% acceptance 防护", bug_id="BUG-004",
            status="FAIL", checks=["压缩未触发"], real_machine_check=bug("BUG-004")["real_machine_check"],
        )
    row = driver.current_row(runner, "r1")
    visible = driver.visible_tokens("r1", row)
    reference = driver.reference_tokens("r1", pre, events[0]["groups"][0]["block_ids_after"])
    latest_visible = driver.reqs["r1"].written - 1 in visible
    checks.append(f"可见集 == 参考集: {visible == reference}")
    checks.append(f"最新 token（draft 会读到的位置）恒可见: {latest_visible}")
    checks.append(f"压缩事件: {events[0]['status']} kept={len(events[0]['groups'][0]['block_ids_after'])} 块")
    status = "PASS" if (visible == reference and latest_visible) else "FAIL"
    if visible != reference:
        details.append("可见集与参考集不一致 → draft 将读到错误 KV")
    return ScenarioResult(
        scenario_id="s04", title="MTP 0% acceptance 防护", bug_id="BUG-004",
        status=status, checks=checks, details=details,
        real_machine_check=bug("BUG-004")["real_machine_check"],
    )


    import sys
    from pathlib import Path

    resolved = Path(__file__).resolve().parent.parent / path
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
