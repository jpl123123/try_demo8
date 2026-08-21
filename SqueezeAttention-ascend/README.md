# SqueezeAttention-ascend v0.3.1

把 [SqueezeAttention](https://github.com/Hsword/SqueezeAttention)（逐层重要性 → KMeans 聚类 →
逐层 KV 预算 → StreamingLLM 式 sink+recent drop）适配到 **vllm-ascend v0.23.0** 的 monkeypatch
包：**不改动 vllm-ascend 源码一行**，pip 安装后 env 开关激活，每次推理心跳证明进入核心代码。

算法本体（上游 `utils_hh/modify_llama_drop.py` 逐行移植）：prefill 首遍逐层捕获
`cos_sim(层输入, 层输出)`（逐 token 均值）→ 1D KMeans(3) 聚类 → class3（cos 最高 = 变化最小
= 最不重要）拿 `kv_class3` 小预算、class1/2 分剩余预算（总预算守恒 ≈ `L × ini_size × prompt_len`）
→ 每层窗口 = sink(start_size) + 尾部 (window − start_size)。

## 1. 安装

> **v0.3.1（2026-08-21 真机反馈修复，必须重装）**：① 修复"真机上无任何 squeeze 日志"——
> 两工具同开时默认进入 **compose 模式**（不再静默让位），squeeze 出预算、kvpress 唯一驱逐，
> 让位时也会打 INFO 原因；② 修复 prefill_len 懒回填（与 kvpress 相同的真机时序问题）；
> ③ seam hit 计数接入。`pip uninstall SqueezeAttention-ascend kvpress-ascend` 后重装。

```bash
cd SqueezeAttention-ascend && pip install .
cd kvpress-ascend && pip install .   # 两个包可同装同开
```

## 2. 拉起方式（env 与你的启动命令一致）

```bash
export squeeze=1
export SQZ_ASCEND_INI_SIZE=0.21
export SQZ_ASCEND_KV_CLASS3=0.08
export SQZ_ASCEND_LOG=1
export kvpress=1 ...   # 可同时开 kvpress（见 kvpress-ascend/README.md）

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

## 3. env 参数表

| env | 默认 | 说明 |
|---|---|---|
| `squeeze` / `SQZ_ASCEND_ENABLE` | 关 | 总开关 |
| `SQZ_ASCEND_INI_SIZE` | 0.21 | 每层初始 KV 预算（占 prompt 长度的比例，总预算 = L × ini_size） |
| `SQZ_ASCEND_KV_CLASS3` | 0.08 | class3（最不重要层）的单层预算比例 |
| `SQZ_ASCEND_START_SIZE` | 4 | sink token 数（StreamingLLM 头保留） |
| `SQZ_ASCEND_DROP_INTERVAL` | 1 | decode 期 drop 间隔（步）；1 = 超过窗口即 drop |
| `SQZ_ASCEND_MIN_TOKENS` | 1024 | 低于该 token 数不压缩 |
| `SQZ_ASCEND_DISABLE_SPEC` | 0 | 紧急开关：投机解码下整体关闭 drop |
| `SQZ_ASCEND_SPEC_COMPRESS_GIDS` | `0` | 投机解码下允许 drop 的 KV group（draft 组永不碰） |
| `SQZ_ASCEND_ALLOW_SPEC` | 1 | 投机解码下启用 MTP 安全 drop（默认开） |
| `SQZ_ASCEND_LOG` / `SQZ_ASCEND_LOG_CORE` | 0 | 启动日志 / 每次校准与 drop 的 `[squeeze-ascend][CORE]` 行 |
| `SQZ_ASCEND_STEP_LOG` | 1 | 每步心跳（seam 探针） |
| `SQZ_ASCEND_DRY_RUN` | 0 | 只算不改写 |
| `SQZ_ASCEND_POLICY` | 空 | `primary`/`defer`/`compose` |

### 组合模式 compose（与 kvpress 同开，默认）

两工具同时 export（`kvpress=1` + `squeeze=1`）即默认 compose，无需额外 env：
squeeze 只做层预算（校准 + 把每层窗口发布到 runner 桥，`compose_deferred_views` 计数），
**不做物理 drop**；kvpress 按预算做唯一一次驱逐（`compose_budget_used` 计数）。心跳中
squeeze 仍打 `entered calibration`（预算来源可观测），但不再打 drop 事件。
显式 `SQZ_ASCEND_POLICY=primary|defer` 可退出 compose 走 owner 让位裁决。

## 4. 心跳样例

```
INFO squeezeattention_ascend: [squeeze-ascend][CORE] entered calibration req=chatcmpl-1 ini_size=0.210 kv_class3=0.080 global_window=430 layers=48 windows_min=163 windows_max=563
INFO squeezeattention_ascend: [squeeze-ascend][CORE] entered drop_block_ids req=chatcmpl-1 stage=prefill ini_size=0.210 kv_class3=0.080 kept_blocks=28/128
INFO squeezeattention_ascend: [squeeze-ascend][STEP] step=12 seams=4/4 hit=11 FAIL= press=SqueezeAttention step_events=2 applied=4 calibrated=2
```

## 5. 机制取舍与近似（如实说明）

- **物理 compact 路线**（同 kvpress-ascend）：块表行重写 + 调度端真回收；`--no-enable-prefix-caching`
  下无 hash 顾虑；MTP 下 draft 组永不改写 + effective-input override 三件套。
- **逐层预算在共享槽映射下的近似**：vLLM 一个 KV group 的所有层共享同一块表行，物理 compact
  无法表达"同组内每层不同保留数"——本包按组取**组内层窗口均值**（总预算守恒仍成立：
  ≈ L × ini_size × prompt_len），组间（MTP draft 组 / 混合模型 group）仍按各自窗口。上游
  HF 版逐层独立窗口的语义在单 group 模型上退化为均值窗口；如需逐层精确表达需视图改写路线。
- **层重要性捕获**：首遍 prefill 捕获；分块 prefill 只取首 chunk（近似，RTR 登记）；无捕获信号
  时退化为均匀窗口（`ini_size` 全层）。
- 模拟覆盖：workbench 115 项 + 本包自测 18 项 + 沙箱 s01-s05 全 PASS；真机核对项见 `RISK_REGISTER.md`。

## 6. 故障排查

| 现象 | 处理 |
|---|---|
| 无 `[squeeze-ascend]` 日志 | 检查 `.pth`/`pip list`/`python -c "import squeezeattention_ascend"` |
| 心跳 `FAIL=...` | 对应 seam 未装（看 ERROR 日志） |
| 校准行永远 uniform | 层 hook 未捕获（模型结构不匹配或分块 prefill）——属预期降级，不是故障 |
| 与 kvpress 同开 | owner 裁决见 kvpress-ascend README §6；两包按职责分工互不覆盖 |
