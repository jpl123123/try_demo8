# Runtime Risk Register（RTR）— compression-ascend workbench

按 vllm-ascend-debugging 技能 §4.6 建立：**模拟覆盖不了的东西逐项登记，随代码交付**。
每条写明：为什么模拟覆盖不了 / 真机验证方法 / fail-soft 兜底。配套文件：
`step_driver.py`（L2 步骤驱动）、`invariants`（见 step_driver 模块头 I1-I4）、
`suite/real_machine/probe_seams.py`（真机 seam 探针，`KV_ASCEND_TEST_REAL=1` 运行）。

## 通用条目（模拟固有边界）

| # | 风险 | 为什么模拟覆盖不了 | 真机验证方法 | fail-soft 兜底 |
|---|---|---|---|---|
| R1 | CANN/FA 算子数值差异（softmax、融合注意力） | L2 驱动只验证块/槽/可见集，不算注意力数值 | 真机 A/B：压缩前后 logits/生成对比（精度对照清单） | 压缩是近似，不改变 kernel 路径；press 打分失效时退化为 streaming 保留 |
| R2 | cudagraph/ACL graph 捕获与回放 | 离线无图捕获；hook 在编译期可能被追踪进图（技能 §0.0 哲学二） | 真机 `FULL_DECODE_ONLY` 下跑通 + 心跳 seam 计数 | 评分/触发全部走 worker 侧非编译期路径；hooks 仅 eager prefill 武装（`enforce_eager`） |
| R3 | 流/同步竞态（`.item()` 同步、异步拷贝） | 模拟无设备流语义 | 长跑稳定性 + 性能基线 | 热路径不 `.item()`；块表改写先于 `commit_block_table` |
| R4 | 前缀缓存 hash 交互（`block_hash` 身份） | 模拟不实现 prefix-cache 表 | 真机开 prefix caching 对照 | 回收前 `_maybe_evict_cached_block` 清身份；`--no-enable-prefix-caching` 可关 |
| R5 | MTP draft 一致性（跨 attend 主 KV、draft group 块表、有效坐标） | 模拟无 draft/target 双模型；I5 只验证"有效位置落在存活块内"，不算注意力数值 | 真机 MTP 接受率 A/B：`Mean acceptance length` / `Per-position acceptance rate` 必须 > 0（对照 `CRASH_ANALYSIS_20260821.md` 的 A/B 流程） | **v0.2 起默认开启**：effective-input override（positions 重定位 + slot mapping 重算 + seq_lens 覆盖）+ 尾保护（在飞 draft 槽恒保留）+ stale `new_block_ids` 裁剪；紧急开关 `KVPRESS_ASCEND_DISABLE_SPEC=1` / `SQZ_ASCEND_DISABLE_SPEC=1` |
| R6 | 性能（显存带宽、kernel 时长） | 模拟测不了性能 | 吞吐/首 token 延迟基线 | 压缩本身省显存；不做任何同步放大 |

## 布局/实现假设（本仓库代码的已知依赖）

| # | 风险 | 位置 | 真机验证 | 兜底 |
|---|---|---|---|---|
| R10 | kv_cache tensor 布局推断（4D/NZ 5D/3D 拍平） | `kvpress_ascend/core/kv_readers.py` | 真机 `kv_cache[layer].shape` 与推断一致 | 推断失败返回 None → Knorm 等 press 退化为无打分选择（warning 日志） |
| R11 | `input_batch.query_start_loc` 切片映射（SqueezeAttention 校准） | `squeezeattention_ascend/integration/layer_hooks.py` | 真机 eager prefill 下 scored_layers>0 | 无信号 → uniform 窗口（技能：退化路径必须有） |
| R12 | `scheduler_output.scheduled_cached_reqs` / `new_reqs` 字段名 | `integration/worker_patch.py` | 真机心跳日志核对 | 全部 `getattr` 防御；取不到就跳过该步 |
| R13 | `kv_cache_events` declared 字段的跨进程保真 | `core/events.py` | 真机事件数 == 期望 freed 数 | 动态属性回退 + 调度端 warning-skip |
| R14 | 块粒度压缩的精度损失（块内混合保留） | 各 press | 真机精度对照 | 保留块向上取整（`block_pad`），末尾块恒保留 |
| R15 | 并行编辑/双包共存（owner 语义） | 两包 integration | 真机同开两包心跳 | 各自独立状态；scheduler 端事件按包独立消费 |
| R16 | 有效位置重定位与 slot mapping 重算（v0.23 Triton `compute_slot_mapping(num_reqs, qsl, positions)` 路径） | `kvpress_ascend/integration/input_override.py` | 真机心跳日志 + 容量校验不报 `BLOCK_TABLE_CAPACITY_MISMATCH`；压缩后下一个 decode 步正常 | 校验 fail-loud（不静默写坏）；异常时 warning 并跳过该步覆盖 |
| R17 | seq_lens 覆盖同步进 Ascend 元数据缓冲（`runner.seq_lens` / `optimistic_seq_lens_cpu` 的 CpuGpuBuffer↔Tensor 两种形态） | `input_override._sync_seq_lens_to_runner_buffers` | 真机 v0.23 张量形态下 seq_lens 生效（MTP 接受率不崩） | 双形态访问器 + copy 失败 warning；形态不识别时跳过覆盖 |
| R18 | stale `new_block_ids` 裁剪的 per-group 结构假设（flat vs 嵌套 list；`scheduled_cached_reqs.new_block_ids` 与 `num_scheduled_tokens` 字段名） | `worker_patch._trim_stale_new_block_ids` | 真机 async scheduling 下块数不漂移、无"行超出预算" | 结构不识别时跳过裁剪（保守：行可能比预算多一块，但不会越界写） |
| R19 | **MTP draft group 保护（真机事故 2026-08-21）**：压缩/丢弃必须只作用于 main full-attention group，draft group 块行绝不改写 | `worker_patch._compressible_gids`（两包） | 真机 `Mean acceptance length` > 1、`Per-position acceptance rate` > 0 | spec decode 激活时默认仅 gid 0 可压缩；`KVPRESS_ASCEND_SPEC_COMPRESS_GIDS` / `SQZ_ASCEND_SPEC_COMPRESS_GIDS` 可配置（A/B 后再开）；回归：`test_mtp_draft_group_protection.py` |
| R20 | **有效位置越界必须 fail-soft（真机事故 2026-08-21：`SLOT_POSITION_OOB max_pos=6916 capacity=6912` 崩掉全部 worker）** | `input_override._clamp_positions_to_capacity` | 真机日志只出现 `SLOT_POSITION_OOB_CLAMPED` warning（一次性），不再 raise | 逐行把 effective base 下移钳入容量（连续、不越界）+ 一次性 warning；任何 override 异常整体降级回原生 prep；回归：`test_mtp_draft_group_protection.py::TestOobClampFailSoft` |
| R21 | **prefill_len 解析时序（真机反馈 2026-08-21：压缩从不触发）**：真机 worker 的 `requests` 镜像在 base `_update_states` 期间才填充，注册时解析 prefill_len=0 | `worker_patch._prefill_len_for` + `_compression_pass` 懒回填 | 真机心跳 `completed`/`step_events` 随压缩增长；KV usage 回落 | 每步对 `prefill_len<=0` 的请求重解析（runner.requests → `input_batch.num_prompt_tokens`）；`skipped_no_prefill_len` 计数；回归：`test_feedback_f1_f4.py`（F1）+ 沙箱 s06 |
| R22 | **完成重锚定容量钳制（真机反馈 2026-08-21：mid-prefill 后完成压缩 keep 超行容量）**：逻辑长度只是坐标空间，物理行只含 kept+新增 token | `worker_patch._compress_one`（PressInput.total_tokens = min(参考长度, len(row)×bs)） | 真机 mid 锚点后完成压缩事件 cache_len_after 有界 | 容量钳制 + `skipped_no_shrink` 计数；回归：`test_feedback_f1_f4.py`（F3） |
| R23 | **双工具同开默认 compose（真机反馈 2026-08-21：squeeze 静默）**：owner 让位不打日志；单 proxy 链不得误 defer | 两包 `__init__.apply()` + `worker_patch._compose_active` | 真机两包 `[CORE]` 心跳同时出现；`compose_budget_used`/`compose_deferred_views` 增长 | 双 gate 无显式 policy → 默认 compose；让位打 INFO；对方 proxy 不存在则不 defer；回归：`test_feedback_f1_f4.py`（F4）+ 沙箱 s07 |

## 保真度缺口声明（技能 §4.2：级别不足必须登记）

- L1 测试的 FakeBlockTable/FakeRunner 只覆盖 worker 路径使用的字段子集；`commit_block_table`
  的 CPU→GPU 拷贝语义未逐字段模拟（真机探针 `test_block_table_fields` 兜底）。
- L2 数值不变量（`test_l2_numerical_invariant.py`）验证**可见集 == 参考集**（集合语义，
  G29）+ **I5 有效坐标在界内**（triattention 精髓），但**不算注意力数值**；注意力数值进入 R1。
- `test_full_loop.py` 标注 L1：多步代理驱动 + 心跳日志断言，未复刻 vllm v1 完整时序
  （那部分由 L2 步骤驱动承担）。
- 真机 seam 探针（`suite/real_machine/`）需 `KV_ASCEND_TEST_REAL=1` 且真实环境
  （vllm==0.23.0 + vllm_ascend 已装）才运行；离线套件自动跳过。
- input-override 的 patched `_prepare_inputs` 在离线环境未与真实 `_prepare_inputs`
  对跑（R16/R17）：L1 用逐字段 FakeRunner 模拟其缓冲读写，真机形态差异进 R16/R17。

## 真机核对清单（技能 §4.8）

- [ ] `python -m pytest` 全绿（离线 123 项 + 真机探针）
- [ ] `KV_ASCEND_TEST_REAL=1 python -m pytest suite/real_machine -q` 全绿
- [ ] 心跳：每次推理 `[kvpress-ascend][CORE]` / `[squeeze-ascend][CORE]` 出现且核心参数正确
- [ ] 压缩前后 logits/生成精度对照（无压缩基线 vs 压缩，误差可接受）
- [ ] 前缀缓存开启/关闭对照
- [ ] MTP 接受率对照（压缩关 vs v0.2 默认开：`Mean acceptance length` > 1、`Per-position acceptance rate` > 0；异常时用 `DISABLE_SPEC=1` 隔离）
- [ ] 长跑稳定性（≥1h，无 ACL 流错误/HCCL watchdog）
- [ ] 性能基线（吞吐/延迟/显存）
