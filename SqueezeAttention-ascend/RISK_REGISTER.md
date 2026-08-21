# SqueezeAttention-ascend 运行时风险登记（RTR）

> 技能 §4.6：每项写清"为什么模拟覆盖不了 / 真机验证方法 / fail-soft 兜底"。

| # | 风险 | 为什么离线覆盖不了 | 真机验证方法 | fail-soft 兜底 |
|---|---|---|---|---|
| R1 | CANN 算子数值差异（cos_sim/softmax） | 无 NPU | 精度 A/B 输出对比 | 捕获失败 → 均匀窗口（ini_size 全层） |
| R2 | 层重要性捕获与 qwen3_next 解码层形态 | qwen3_next `AscendQwen3NextAttention.forward(positions, output, hidden_states)` 参数探测离线只模拟契约 | 心跳 `calibrated=N` 增长 + 校准行 windows_min≠windows_max（非均匀） | 捕获异常跳过该层；全部失败 → 均匀窗口 |
| R3 | 分块 prefill 只捕获首 chunk（近似） | 模拟单步 prefill | 心跳校准行与真实 prompt 长度对齐 | 无（近似已文档化） |
| R4 | cudagraph FULL_DECODE_ONLY | 无图 | 心跳 hit 增长；回放每步取当前 metadata | capturing 守卫 |
| R5 | MTP draft 一致性 | 离线只模拟契约 | acceptance > 0、无 watchdog | draft 组永不 drop；`SQZ_ASCEND_DISABLE_SPEC=1` |
| R6 | 逐层窗口在共享槽映射下退化为组均值（近似） | 设计取舍 | 输出质量 A/B | —（README 明示） |
| R7 | 跨进程事件回传 | 无 vllm 进程 | `reclaim: freed N blocks` 日志 | 属性兜底 + 空安全 |
| R8 | 性能（decode 每步 drop 开销） | 无真机计时 | TPOT 基线对比；`SQZ_ASCEND_DROP_INTERVAL` 调大降频 | interval ≥1 可调 |
| R9 | 多包共存 | 子进程验证 | 双包同开日志 | DEFERRED 让位 |

## 真机核对清单

1. [ ] `pip list` 含 SqueezeAttention-ascend；`.pth` 在 site-packages
2. [ ] 未 export 时零导入（torch not in sys.modules）
3. [ ] 启动日志 `SqueezeAttention-ascend installed (ini_size=0.21 kv_class3=0.08)`；心跳 `seams=4/4 FAIL=` 空
4. [ ] 每请求校准行 `[squeeze-ascend][CORE] entered calibration ... global_window=...`；每次 drop 一行 `entered drop_block_ids`
5. [ ] `reclaim: freed N blocks`；KV 显存随 drop 下降
6. [ ] MTP acceptance > 0；无 SLOT_POSITION_OOB / AIV / watchdog
7. [ ] 精度 A/B 记录
