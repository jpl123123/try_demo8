"""S02 — BUG-002: SLOT_POSITION_OOB（max_pos=6916 > capacity=6912）fail-soft 验证。

触发条件复刻：行容量 6912（432 块 × 16），effective positions 重定位到
6913..6916（有效 base + 主 token + 3 个 draft 槽 = spec_pad 4）。
防护断言：clamp 生效（连续、不越界）、校验器 warn-only、不 raise。
真机核对：日志只出现 SLOT_POSITION_OOB_CLAMPED（一次性）。
"""

from __future__ import annotations

import logging

import numpy as np

from report import ScenarioResult
from real_bugs import bug


def run() -> ScenarioResult:
    from kvpress_ascend.integration.input_override import (
        _clamp_positions_to_capacity,
        _validate_block_table_bounds,
    )

    class NpBuffer:
        def __init__(self, data):
            self.np = data

    class TinyBlockTable:
        def __init__(self, block_size, blocks):
            self.block_size = block_size
            self.num_blocks_per_row = np.array([blocks], dtype=np.int32)
            self.block_table = NpBuffer(np.zeros((1, blocks), dtype=np.int32))

    class TinyInputBatch:
        num_reqs = 1
        block_table = type("M", (), {"block_tables": [TinyBlockTable(16, 432)]})()

    batch = TinyInputBatch()
    positions = np.array([6913, 6914, 6915, 6916], dtype=np.int64)
    req_indices = np.zeros(4, dtype=np.int64)
    seq_lens = np.array([6916], dtype=np.int64)

    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("kvpress_ascend")
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        clamped = _clamp_positions_to_capacity(
            input_batch=batch, req_indices=req_indices,
            effective_positions=positions, num_reqs=1,
        )
        _validate_block_table_bounds(
            input_batch=batch, req_indices=req_indices,
            seq_lens_np=seq_lens, effective_positions=clamped,
            num_reqs=1, validate_seq_lens=True,
        )
    finally:
        logger.removeHandler(handler)

    checks: list[str] = []
    details: list[str] = []
    if clamped is None:
        return ScenarioResult(
            scenario_id="s02", title="SLOT_POSITION_OOB fail-soft", bug_id="BUG-002",
            status="FAIL", checks=["clamp 返回 None（未生效）"],
            real_machine_check=bug("BUG-002")["real_machine_check"],
        )
    contiguous = list(clamped) == [6908, 6909, 6910, 6911]
    in_bounds = int(clamped.max()) < 6912
    warned = any("SLOT_POSITION_OOB" in r for r in records)
    checks.append(f"clamp 后位置 {list(clamped)}（连续且 < 6912: {contiguous and in_bounds}）")
    checks.append(f"产生 SLOT_POSITION_OOB 相关 warning: {warned}")
    checks.append("全程无 raise（worker 不再崩）")
    status = "PASS" if (contiguous and in_bounds and warned) else "FAIL"
    if not warned:
        details.append("未捕获 warning，检查日志过滤")
    return ScenarioResult(
        scenario_id="s02", title="SLOT_POSITION_OOB fail-soft", bug_id="BUG-002",
        status=status, checks=checks, details=details,
        real_machine_check=bug("BUG-002")["real_machine_check"],
    )
