"""Real-machine bug feedback registry (retrieved from all harness workspaces).

每个条目 = 一次真实真机反馈（用户贴的日志/崩溃分析），沉淀为沙箱场景的
"触发条件 + 防护断言 + 真机核对提示"。来源标注到具体文件。

检索范围（2026-08-21）：harness 各项目工作区中的真机事故文档与日志 +
技能 references/bug-catalog.md（C/D/E 系列）。
"""

from __future__ import annotations

BUGS: dict[str, dict] = {
    "BUG-001": {
        "title": "HCCL watchdog ERR02005 rank-3 崩溃（MTP + KV 压缩）",
        "source": "工作区 CRASH_ANALYSIS_20260821.md（真机事故文档）",
        "symptom": (
            "[Rank 3] HCCL watchdog thread terminated with exception: ERR02005 "
            "DIST internal error; Worker proc died; 全 run 0% draft 接受 "
            "(Accepted: 0, Drafted: 288), KV 用量仅 5.7%"
        ),
        "root_cause": (
            "worker 重写了每一个 KV group 的块行（含 MTP draft group）；drafter "
            "读被收缩的 draft 块表 → 系统性错误 → NPU stall → watchdog 杀 rank"
        ),
        "guard": "spec decode 激活时仅主组（gid 0）可压缩，draft 组行绝不改写；"
                 "effective-input overrides + 尾保护 + stale new_block_ids 裁剪",
        "real_machine_check": "Mean acceptance length > 1；Per-position acceptance rate > 0；无 watchdog",
    },
    "BUG-002": {
        "title": "SLOT_POSITION_OOB worker 全崩（max_pos=6916 > capacity=6912）",
        "source": "用户 2026-08-21 真机日志（当前会话）",
        "symptom": (
            "RuntimeError: [kvpress-ascend] SLOT_POSITION_OOB: row=0 gid=0 "
            "max_pos=6916 capacity=6912（差值 = spec_pad = num_spec+1），4 个 "
            "worker 全部崩溃"
        ),
        "root_cause": (
            "effective-input override 把主+draft 槽位置重定位到 effective_base+arange，"
            "行容量按主模型视图短一块；严格校验 raise 违反 fail-soft 铁律"
        ),
        "guard": "_clamp_positions_to_capacity 逐行下移 base 钳入容量 + 一次性 warning；"
                 "校验器 warn-only；override 异常整体降级回原生 prep",
        "real_machine_check": "日志只出现 SLOT_POSITION_OOB_CLAMPED（一次性），不再 raise",
    },
    "BUG-003": {
        "title": "EngineCore reclaim references unknown blocks（跨进程视图竞态）",
        "source": "用户 2026-08-21 真机日志（当前会话）",
        "symptom": "missing=[1728, 2617, 2618, 2619]（worker 侧 hook 后新块，scheduler 视图未同步）",
        "root_cause": "async scheduling 下 scheduler 与 worker 块表视图短暂失配",
        "guard": "调度端 unknown id → warning-skip（不崩、不误释放）；block_ids_before 锚定旧块，"
                 "hook 后新块保留",
        "real_machine_check": "EngineCore 无 'unknown blocks' warning",
    },
    "BUG-004": {
        "title": "MTP draft 从第一步起 0% 接受率（两个事故的共同前兆）",
        "source": "工作区 CRASH_ANALYSIS_20260821.md + 用户会话真机日志",
        "symptom": "Per-position acceptance rate: 0.000, 0.000, 0.000（从首个 decode 步开始）",
        "root_cause": "draft 组块行被改写 + 新 token KV 写入落在重写行之外（槽映射错位）",
        "guard": "draft 组不动 + 有效坐标重定位 + 最新数据恒可见（L2 I3）",
        "real_machine_check": "首步起 acceptance > 0",
    },
    "BUG-005": {
        "title": "心跳静默：seam hit 巨大但 viewed=0（压缩「没进核心」）",
        "source": "技能 references/bug-catalog.md D1（真机心跳 hit=94560 viewed=0）",
        "symptom": "hit 计数增长只证明 forward 被调用，不证明捕获/压缩生效",
        "root_cause": "mark_hit 在 append 循环外无条件执行，诊断误导",
        "guard": "每步心跳：seam 探针 hit>0 + [kvpress-ascend][CORE]/[squeeze-ascend][CORE] 每推理出现",
        "real_machine_check": "grep -c '[kvpress-ascend][CORE]' 随推理数增长",
    },
    "BUG-006": {
        "title": "压缩从不触发（step_events=0 completed=0 skipped=0，KV usage 98.8%）",
        "source": "用户 2026-08-21 真机心跳（当前会话）+ bug-catalog F1",
        "symptom": (
            "每步心跳全部为 0（seams=3/3 但 step_events=0 completed=0 skipped=0 hit=0），"
            "GPU KV cache usage 98.8%、17 running / 15 waiting，无任何物理驱逐"
        ),
        "root_cause": (
            "worker 的 requests 镜像由 base _update_states 在首次 execute 期间才填充；"
            "proxy 注册时解析 prefill_len=0 且从不回填 → 完成/中途触发全部短路"
        ),
        "guard": "prefill_len 懒回填（runner.requests → input_batch.num_prompt_tokens）+ "
                 "skipped_no_prefill_len 计数 + 完成重锚定按物理行容量钳制",
        "real_machine_check": "心跳 completed/step_events 随压缩增长；KV usage 回落；reclaim 日志出现",
    },
    "BUG-007": {
        "title": "双工具同开第二工具静默（真机无 squeeze 日志）",
        "source": "用户 2026-08-21 真机日志（当前会话）+ bug-catalog F4",
        "symptom": "导出 kvpress=1 + squeeze=1 只出现 [kvpress-ascend] 日志，无任何 squeeze 日志",
        "root_cause": "owner 仲裁让后装者静默让位且不打日志",
        "guard": "双 gate 同开无显式 policy → 默认 compose（squeeze 出预算、kvpress 唯一驱逐）；"
                 "让位打 INFO 原因；compose 检测要求对方 proxy 真实存在",
        "real_machine_check": "两包 [CORE] 心跳同时出现；compose_budget_used / compose_deferred_views 增长",
    },
}


def all_bugs() -> list[str]:
    return list(BUGS)


def bug(bug_id: str) -> dict:
    return BUGS[bug_id]
