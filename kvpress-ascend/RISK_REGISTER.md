# kvpress-ascend 运行时风险登记（RTR）

> 技能 §4.6：模拟覆盖不了的东西逐项登记，每项写清"为什么模拟覆盖不了 / 真机验证方法 / fail-soft 兜底"。

| # | 风险 | 为什么离线覆盖不了 | 真机验证方法 | fail-soft 兜底 |
|---|---|---|---|---|
| R1 | CANN 算子数值差异（打分/softmax fp32 上转） | 无 NPU，CPU 数值≠CANN 数值 | 精度 A/B：关闭 vs 开启压缩同 prompt 输出对比（top-1 一致率） | 打分失败 → 退化为 recency 选择，压缩照常发生 |
| R2 | cudagraph FULL_DECODE_ONLY 捕获/回放 | 图捕获期元数据是假的，离线无图 | 启动后看心跳 hit 数增长；`FULL_DECODE_ONLY` 下每步从当前 metadata 取参 | 捕获期 `_EXTRA_CTX.capturing` 守卫；一切失败走原路径 |
| R3 | 流/同步竞态（async scheduling） | 无设备流 | 长跑稳定性 + `skipped_error` 计数恒 0 | 全部 hook try/except + 每步降级 |
| R4 | 前缀缓存 hash 交互 | 本项目 `--no-enable-prefix-caching` 关闭；开启时物理搬移破坏 hash | 若开启 prefix caching：A/B 输出一致 + 无 hash 冲突告警 | 事件回收前 `_maybe_evict_cached_block` 清 hash 身份 |
| R5 | MTP draft 一致性（draft 组块行、有效坐标重定位） | draft 元数据在 sample_tokens 内重建，离线只模拟契约 | `Mean acceptance length > 1`、`Per-position acceptance rate > 0`、无 HCCL watchdog | draft 组永不压缩（gid 过滤）；`*_DISABLE_SPEC=1` 紧急关闭 |
| R6 | 性能（热路径 item/同步/每步分配） | 无真机计时 | 对比 TPOT/首 token 延迟基线；心跳每步开销 | 打分层数 cap（8 层）、增量逻辑、无 .item() 热路径 |
| R7 | 布局推断假设（kv cache 张量 4D 主布局） | 只测了 4D/5D-NZ/3D 扁平 | 真机日志确认打分路径（`scored` 统计） | 读不到 keys → 返回 None → recency 兜底 |
| R8 | 共享槽映射 → 组内层打分均值（逐层差异近似） | 设计取舍，非 bug | 输出质量 A/B | —（README 明示） |
| R9 | 分块 prefill 完成判定（262144 prompt） | 模拟只到 4096 | 心跳 `reason=mid_prefill` 出现 + `completed` 计数 | G1 判定 `before+sched`；G20 补检；mid-prefill 渐进锚点 |
| R10 | 跨进程事件回传（kv_cache_events 字段） | 无 vllm 进程 | 回收日志 `reclaim: freed N blocks` 出现 | 进程内属性兜底 + 读侧空安全 |
| R11 | 多包共存（KV_ASCEND_OWNER） | 测试用子进程验证门控 | 双包同开日志：一个 install、一个 DEFERRED | 让位包只观测，心跳仍打 |

## 真机核对清单（上真机后逐项销项）

1. [ ] `pip list` 含 kvpress-ascend/SqueezeAttention-ascend；`python -c "import kvpress_ascend"` 成功
2. [ ] 未 export 时 `python -c "import kvpress_ascend; assert 'torch' not in sys.modules"`（零导入）
3. [ ] 启动日志出现 `kvpress-ascend installed (press=SnapKV ratio=0.5)`；心跳 `seams=3/3 FAIL=` 空
4. [ ] 每推理至少一行 `[kvpress-ascend][CORE] press=SnapKV entered compress() ... ratio=0.500`（含核心参数）
5. [ ] `reclaim: freed N blocks` 出现；`npu-smi` KV 显存随压缩下降
6. [ ] MTP：`Mean acceptance length > 1` / `Per-position acceptance rate > 0`（首步起）
7. [ ] 心跳 `skipped_error=0`；无 AIV/`SLOT_POSITION_OOB` 崩溃；无 HCCL watchdog
8. [ ] 精度 A/B：同 prompt 开/关压缩输出质量对比记录
