# Ascend 910B4 模拟真机验证沙箱（Simulated Real-Machine Sandbox）

把**历次真机 bug 反馈**（用户贴的日志/崩溃分析）固化为可离线执行的验证场景。
**coding 完成后、上真机之前**调用本沙箱：每个场景复刻真实故障的触发条件，
断言当前代码的防护行为（fail-soft / 正确性），全部 PASS 后才值得上真机做二次验证。

## 算力约束（本机 MacBook Pro M4 / 24GB）

- 纯 CPU、**不加载任何模型权重**、不 import vllm/vllm_ascend、不联网；
- 全场景运行约 0.5s，进程峰值内存 ~280MB（含解释器 + torch/sklearn 运行时，
  预算 512MB）；张量本身 <50MB；
- 包解析：已 pip 安装 → `KV_ASCEND_PKG_ROOT`（指向含两个 `*-ascend` 包的工作区）→ 当前工作目录 → 套件父目录。

## 用法

```bash
cd ~/.dsh/skills/vllm-ascend-debugging/workbench/ascend910b4-sandbox
/opt/anaconda3/bin/python run_sandbox.py                  # 全场景
/opt/anaconda3/bin/python run_sandbox.py --scenario s02   # 单场景
/opt/anaconda3/bin/python run_sandbox.py --json report.json
echo $?    # 0 = 全 PASS（可上真机）；1 = 有 FAIL（先修复，禁止上真机）
```

## 场景 = 真机 bug 反馈库（real_bugs.py 检索沉淀）

| 场景 | 真机 bug | 来源 | 防护断言 | 真机核对提示 |
|---|---|---|---|---|
| s01 | BUG-001 HCCL watchdog ERR02005（rank-3 崩溃 + 0% 接受） | 工作区 `CRASH_ANALYSIS_20260821.md`（真机事故文档） | draft 组行绝不被改写；主组正常收缩；事件只含 gid 0 | Mean acceptance length > 1；无 watchdog |
| s02 | BUG-002 SLOT_POSITION_OOB（max_pos=6916 > capacity=6912） | 用户 2026-08-21 日志 | clamp 连续且不越界；warn-only；不 raise | 日志只出现 OOB_CLAMPED |
| s03 | BUG-003 reclaim unknown blocks（missing=[1728,2617,2618,2619]） | 用户 2026-08-21 日志 | warning-skip 不崩、不误释放、视图不破坏 | EngineCore 无 unknown blocks warning |
| s04 | BUG-004 MTP draft 首步起 0% 接受率 | 两个事故的共同前兆 | 可见集==参考集；最新 token 恒可见（L2 I3） | 首步起 acceptance > 0 |
| s05 | BUG-005 心跳静默（hit 巨大但 viewed=0） | 技能 bug-catalog D1 | proxy 已安装；[CORE] 心跳每请求 ≥1；事件带核心参数 | grep -c "[kvpress-ascend][CORE]" 随推理增长 |
| s06 | BUG-006 压缩从不触发（step_events=0 completed=0，KV 98.8%） | 用户 2026-08-21 心跳 + bug-catalog F1 | 注册后懒回填 prefill_len → 压缩事件照常产生、行收缩、CORE 心跳 | 心跳 completed/step_events 增长；KV usage 回落 |
| s07 | BUG-007 双工具同开第二工具静默（无 squeeze 日志） | 用户 2026-08-21 日志 + bug-catalog F4 | 默认 compose（双 proxy 恰好一次驱逐、squeeze 无重复事件）；单 proxy 链不 defer | 两包 [CORE] 心跳同时出现；compose 计数增长 |

## 流程（集成平台内调用）

1. coding 完成 → `run_sandbox.py` 全场景 → **全部 PASS**
2. 报告中的"真机核对"项 = 上真机后逐条对照（metrics / 日志 / dmesg / npu-smi）
3. 真机二次验证通过后，按 §3.1b 纪律把任何新反馈固化进 real_bugs.py + bug-catalog + 回归测试

## 目录

```
ascend910b4-sandbox/
├── run_sandbox.py      # 入口（自带 runner，无 pytest 依赖）
├── profile.py          # 910B4 验证画像（启动配置边界 + 事故量化特征）
├── real_bugs.py        # 真机 bug 反馈库（BUG-001..007，来源标注）
├── report.py           # 报告聚合 + JSON 导出
└── scenarios/          # s01..s07：每个真机 bug 一个验证场景
```
