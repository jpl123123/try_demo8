# kvpress-ascend v0.3.1

把 [kvpress](https://github.com/vLLM-KVPress/kvpress) 的 KV 压缩机制（SnapKV / StreamingLLM /
H2O / PyramidKV / Knorm / TOVA / DecodingPress）适配到 **vllm-ascend v0.23.0** 的 monkeypatch
包：**不改动 vllm-ascend 源码一行**，pip 安装后通过 env 开关激活，每次推理打心跳日志证明进入核心代码。

技术路线：**物理 compact（尾部块搬移 + 块回收）**——worker 块表行重写 + 调度端
`block_pool.free_blocks` 真回收 + effective-input override（positions / slot mapping / seq_lens
重定位，MTP 安全三件套）。参考实现：`tri_3_5-fix-partial-rope-qwen35-v0.23.0`（triattention）。

---

## 1. 安装（两个包都装，一起生效）

> **v0.3.1（2026-08-21 真机反馈修复，必须重装）**：修复"真机上压缩从不触发"（
> `step_events=0 completed=0`）——worker 的 `requests` 镜像在 `_update_states` 期间才填充，
> 注册时解析不到 `prefill_len` 导致永久跳过；现按 triattention 方式**懒回填**
> （runner.requests → `input_batch.num_prompt_tokens`），并新增 `skipped_no_prefill_len` 计数。
> 同时：完成时压缩按**物理行容量钳制**重锚定（mid-prefill 后行只含 kept+新增 token）、
> seam hit 计数接入（`hit=0` 是探针未接线，现已修复）、双工具默认 compose 生效。
> 旧版本请 `pip uninstall kvpress-ascend SqueezeAttention-ascend` 后重装。

```bash
cd kvpress-ascend && pip install .
cd SqueezeAttention-ascend && pip install .
```

安装后 `kvpress_ascend.pth` 与 `squeeze_ascend.pth` 落在 site-packages，vllm 每个进程
（API server / engine-core / worker）启动时自动加载；同时注册 `vllm.general_plugins` 入口
（vllm 自身插件加载时机兜底）。卸载/重装：`pip uninstall kvpress-ascend SqueezeAttention-ascend`。

## 2. 拉起方式（与你的启动命令完全一致）

```bash
export kvpress=1
export KVPRESS_ASCEND_PRESS=SnapKV
export KVPRESS_ASCEND_RATIO=0.5
export squeeze=1
export SQZ_ASCEND_INI_SIZE=0.21
export SQZ_ASCEND_KV_CLASS3=0.08
export KVPRESS_ASCEND_LOG=1
export SQZ_ASCEND_LOG=1

vllm serve /softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp \
  --served-model-name "qwen3.5" --host 0.0.0.0 --port 8989 \
  --data-parallel-size 1 --tensor-parallel-size 4 \
  --max-model-len 262144 --max-num-batched-tokens 4096 --max-num-seqs 128 \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative_config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --trust-remote-code --async-scheduling --allowed-local-media-path / \
  --quantization ascend --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --additional-config '{"enable_cpu_binding":true}' \
  --hf-overrides '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4,"original_max_position_embeddings":262144}}}'
```

不 export 任何开关 = 两个工具完全不介入（零导入、零开销）。

## 3. env 参数表

| env | 默认 | 说明 |
|---|---|---|
| `kvpress` / `KVPRESS_ASCEND_ENABLE` | 关 | 总开关 |
| `KVPRESS_ASCEND_PRESS` | `SnapKV` | `SnapKV`/`StreamingLLM`/`H2O`/`PyramidKV`/`Knorm`/`TOVA`/`DecodingKnorm` 等 |
| `KVPRESS_ASCEND_RATIO` | 0.5 | 压缩比（删掉的比例，0 ≤ r < 1） |
| `KVPRESS_ASCEND_START_SIZE` | 32 | StreamingLLM sink token 数 |
| `KVPRESS_ASCEND_MIN_TOKENS` | 1024 | 低于该 token 数的请求不压缩 |
| `KVPRESS_ASCEND_MID_PREFILL` | 1 | 渐进式中途压缩（长 prompt 鸡生蛋防护，bug G17/B2） |
| `KVPRESS_ASCEND_MID_PREFILL_BUDGET` | 16384 | 首个中途锚点 token 数 |
| `KVPRESS_ASCEND_MID_PREFILL_REFRESH` | 16384 | 锚点推进步长 |
| `KVPRESS_ASCEND_TARGET_SIZE` / `INTERVAL` | 1024 / 512 | DecodingPress 目标长度 / 压缩间隔 |
| `KVPRESS_ASCEND_DISABLE_SPEC` | 0 | 紧急开关：投机解码下整体关闭压缩 |
| `KVPRESS_ASCEND_SPEC_COMPRESS_GIDS` | `0` | 投机解码下允许压缩的 KV group（draft 组永不碰） |
| `KVPRESS_ASCEND_ALLOW_SPEC` | 1 | 投机解码下启用 MTP 安全压缩（默认开） |
| `KVPRESS_ASCEND_LOG` | 0 | 启动/心跳日志 |
| `KVPRESS_ASCEND_LOG_CORE` | 0 | 每次压缩 `[kvpress-ascend][CORE]` 核心行 |
| `KVPRESS_ASCEND_STEP_LOG` | 1 | 每步心跳（seam 探针） |
| `KVPRESS_ASCEND_DRY_RUN` | 0 | 只算不改写 |
| `KVPRESS_ASCEND_POLICY` | 空 | `primary`/`defer`/`compose`（多包共存裁决） |

### 组合模式 compose（两个工具同开，且只驱逐一次）

kvpress 与 SqueezeAttention 同时 export 时（`kvpress=1` + `squeeze=1`），**默认自动进入
compose 模式**（无需额外 env）：squeeze 决定每层保留多少（层维度预算），kvpress 决定
保留哪些（token 维度选择），**由 kvpress 执行唯一一次物理驱逐**。只有单工具导出或显式
`*_POLICY=primary|defer` 时才走 owner 让位裁决。

心跳会看到：squeeze 每请求一行 `entered calibration`（预算），kvpress 每请求一行
`entered compress()`（选择+驱逐），计数器 `compose_budget_used` / `compose_deferred_views` /
`compose_wait_budget` 证明分工。kvpress 先装时其完成压缩会晚一步看到预算（`compose_wait_budget`），
由 G20 补检下一步触发——两种安装顺序都有回归测试。

## 4. 心跳样例（每次推理证明 patch 进了核心代码 + 核心参数）

```
INFO kvpress_ascend: [kvpress-ascend][CORE] press=SnapKV entered compress() req=chatcmpl-1 reason=prefill ratio=0.500 orig=262144 kept_blocks=8192/16384
INFO kvpress_ascend: [kvpress-ascend][STEP] step=37 seams=3/3 hit=129 FAIL= press=SnapKV step_events=1 completed=1 skipped=0
INFO kvpress_ascend: kvpress-ascend reclaim: freed 8192 blocks (1 events)
```

真机核对：`grep -c '\[kvpress-ascend\]\[CORE\]' vllm.log` 随推理数增长；每次请求压缩事件一行。

## 5. 机制取舍与边界（如实说明）

- **为什么物理 compact 而不是视图改写**：本项目 `--no-enable-prefix-caching`，物理搬移无
  prefix-cache hash 顾虑，且能**真正回收 KV 显存**（调度端 free 块）；代价是需
  effective-input override（本包已实现，MTP 下默认开启）。
- **MTP/投机解码**：`qwen3_5_mtp` 的 draft 组是独立 KV group——**draft 组块行绝不改写**
  （`_compressible_gids` 默认只压主组 gid 0）；压缩后 positions/slot mapping/seq_lens 按
  `effective_base + arange` 重定位 + 尾保护 + stale `new_block_ids` 裁剪，draft 接受率不受影响。
- **块粒度近似**：保留集是块级（主组 bs=16）；同组内所有层共享块行，打分取组内层均值。
- **长上下文**：262144 prompt 必然分块 prefill；mid-prefill 渐进锚点默认开启，避免
  "完成时才压缩但显存早已耗尽"（鸡生蛋）。
- **物理边界**：worker 侧 patch 本身不持有调度器；块回收经跨进程事件（`kv_connector_output.kv_cache_events`）
  由 engine-core 执行。事件链路断裂会表现为"压缩了但 KV 不降"——查回收日志。
- 模拟覆盖：L0/L1/L2 离线全绿（workbench 115 项 + 本包自测 30 项）+ 沙箱 s01-s05 全 PASS；
  CANN 算子数值/图捕获/流同步等需真机核对，见 `RISK_REGISTER.md`。

## 6. 故障排查

| 现象 | 处理 |
|---|---|
| 无任何 `[kvpress-ascend]` 日志 | `pip list | grep kvpress-ascend`；site-packages 是否有 `.pth`；`python -c "import kvpress_ascend"` |
| 心跳 `FAIL=...` | 对应 seam 未装上（先看 ERROR 日志）；engine-core 进程未加载插件 → 检查 `vllm.general_plugins` 入口 |
| `skipped_error` 增长 | 某 seam API 对不上，开 debug 日志看 traceback |
| 压缩了但 KV 显存不降 | 事件回传/回收未执行：查 `reclaim: freed N blocks` 日志 |
| 与 SqueezeAttention-ascend 同开只有一个生效 | 默认先装者（kvpress_ascend.pth < squeeze_ascend.pth）为 owner；`*_POLICY=primary` 显式指定 |
