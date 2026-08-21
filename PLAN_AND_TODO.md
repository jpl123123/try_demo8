# PLAN_AND_TODO — kvpress-ascend / SqueezeAttention-ascend → vllm-ascend v0.23.0 适配

> 流水线：读技能 → 读代码 → 本计划 → coding（write 工具直写文件）→ 模拟 debug → 沙箱 → 交付。
> 约束：**vllm-ascend-releases-v0.23.0 一行不改**；两包均以 `*-ascend.pth` + env 门控注入；
> 每次推理心跳证明进入核心代码与核心参数；用户启动命令（Qwen3.5-MTP / TP4 / 262144 / SnapKV 0.5 /
> squeeze 0.21+0.08 / no-prefix-caching / FULL_DECODE_ONLY / async）原样支持。

---

## 1. 两工具自身的 KV 管理机制（阅读结论）

### 1.1 kvpress（kvpress-main 0.5.4）
- **Press 抽象**：`BasePress.compress(module, hidden_states, keys, values, attentions, kwargs)` → 压缩后的
  (keys, values)；`forward_hook` 挂在每层 `self_attn` forward 之后，**仅在 prefill 触发一次**
  （`is_prefilling` 判定），把压缩结果写回 HF cache 层（物理 gather 压缩或 `masked_key_indices` 假压缩）。
- **ScorerPress**：`score()` 给每 token 打分 → `topk(n_kept)` 保留（每 batch×kv_head 独立），
  `n_kept = int(k_len * (1 - compression_ratio))`。
- **SnapKV**：最后 window(64) 个 query 与全部 key 做窗口注意力（fp32 softmax）→ 按 query 维求均值 →
  avg_pool1d(kernel=5) 平滑 → 按 GQA 组均值；尾部 window 槽用 max+1 保底（窗口永不被剪）。
- **StreamingLLM**：纯位置打分：保留 `n_sink` 头 + 尾部 `k_len - n_sink - n_pruned`。
- **H2O**（本仓无独立实现，适配包补充）：观测注意力列和（H2O 语义）+ 最近窗口保底。
- **PyramidKV**：SnapKV 打分 + 逐层金字塔预算 `get_layer_budget(layer_idx)`（beta 控制陡峭度）。
- **Knorm**：`-||key||₂`；**TOVA**：最后 1 个 query 的注意力。
- **DecodingPress**：decode 期每 `compression_interval` 步（或 q_len ≥ target_size）用基 press
  压缩到 `target_size`（二分找 ratio）。
- 触发语义：prefill 一次性；物理压缩后 cache 长度收缩，后续位置用**逻辑 position_ids**。

### 1.2 SqueezeAttention（SqueezeAttention-main）
- **层重要性**：prefill 首遍（batch=1）逐层捕获 `cos_sim(层输入, 层输出)`（逐 token 求均值）。
- **聚类**：KMeans(n_clusters=3) 于 L×1 的层均值；按中心升序 class1/2/3；
  `a = (L*ini_size − n3*kv_class3) / (n1+n2)`；
  `window[class1/2] = int(a*prompt_len)`，`window[class3] = int(kv_class3*prompt_len)`（预算守恒 ≈ L*ini_size）。
- **drop**（llama 变体，物理）：每层 cache 超过 window 时保留 `[0, start_size) + 尾部 (window−start_size)`，
  其余物理切掉（StreamingLLM 式 sink+recent，逐层独立）。
- 旋钮：`INI_SIZE`（占 prompt 比例）、`KV_CLASS3`（class3 比例）、`start_size`（sink 数）。

### 1.3 移植目标形态（vLLM v1 块式缓存）
```
memory(KV) = 2 × N_tokens × N_layer × N_head × d_head × sizeof(dtype)
```
- 两个工具都压 `N_tokens`（token 维度）；squeeze 额外压 `N_layer × N_tokens`（层维度预算）。
- vLLM 表达：物理 compact 路线（**本项目选型 B**，见 §2）——worker 块表行重写 + 调度端块回收 +
  effective-input override（positions/slot mapping/seq_lens 重定位）+ 尾保护 + stale new_block_ids 裁剪。

## 2. 技术路线决策（§2.3b 决策表）

| 维度 | 决策 |
|---|---|
| 路线 | **B. 尾部块物理搬移（compact）**——workbench 测试契约即物理行重写（`_rewrite_row`/`block_ids_after`/调度端 `free_blocks`）；`--no-enable-prefix-caching` 下无 hash 顾虑 |
| 前缀缓存 | 本项目关闭（`--no-enable-prefix-caching`）→ 无需 force；开启时视图安全但物理行需 force（RTR 登记） |
| 粒度 | 块级（block_size=16 主组；MTP draft 组 bs=8） |
| 逐层/逐请求 | 共享槽映射 → **每 group 统一 keep set**：kvpress 用组内层打分均值；squeeze 用组内层 window 均值（预算守恒保持）——README/RTR 明示该近似 |
| 资源回收 | **打通**：事件回传（`kv_connector_output.kv_cache_events` declared 字段）→ scheduler 侧 `req_to_blocks` 收缩 + `block_pool.free_blocks`（复用前 `_maybe_evict_cached_block`） |
| 参考实现 | triattention（`tri_3_5-.../triattention/vllm/runtime/`）：effective_overrides / input_patch_vllm_v1_backend / scheduler 回收 / runner proxy / 事件桥 |

## 3. 补丁面（全部运行时 monkeypatch，vllm-ascend 零改动）

| seam | 位置（v0.23.0 源码核实） | 动作 |
|---|---|---|
| S1 捕获（kvpress 可选） | `AscendAttentionBackendImpl.forward`(attention_v1.py:1479)（+C8:1557） | prefill 态捕获 TND query 尾窗口（`_EXTRA_CTX.is_draft_model/capturing` 守卫）→ SnapKV 打分 |
| S2 层 hook（squeeze） | `runner.model.layers[i].self_attn.forward`（vllm Attention；qwen3_next 为 AscendQwen3NextAttention） | 捕获层输入/输出 → cos_sim 层重要性 |
| S3 压缩执行（两包） | `NPUWorker.execute_model`(worker.py:611) 包装 → runner proxy 惰性安装 | proxy 在 base execute 前跑压缩 pass：判定触发 → press/窗口选块 → 尾保护 → `_rewrite_row`（BlockTable.add_row 替换语义, block_table.py:125） |
| S4 effective-input override | `NPUModelRunner._prepare_inputs`(model_runner_v1.py:862) 类级包装 | 原 prep 后：positions 重建（`_positions_np_buf` 写 `effective_base+arange`）→ `_clamp_positions_to_capacity` → `block_table.compute_slot_mapping(num_reqs, qsl.gpu, positions)`（:1283 Triton 路径）→ seq_lens 覆盖并同步 `optimistic_seq_lens_cpu`（CPU tensor）+ `self.seq_lens`（GPU tensor） |
| S5 调度回收 | `vllm.v1.core.sched.scheduler.Scheduler.update_from_output` 包装 | `read_events`（kv_connector_output.kv_cache_events / 进程内兜底）→ `apply_compression_events`：逐 gid 校验（重复/越界/unknown→warn-skip）→ `req_to_blocks` 重组（保留 hook 后新块）→ `_maybe_evict_cached_block`+`free_blocks` |
| S6 心跳 | 每步 proxy 尾部 | `[kvpress-ascend][CORE] press=SnapKV entered compress() ratio=0.500 ...` / `[squeeze-ascend][CORE] entered calibration ini_size=0.210 ... global_window=...` + seam 探针 |

**MTP/投机语义**：`qwen3_5_mtp` → `AscendStep3p5MTPProposer`（draft 独立 KV group，sample_tokens 内重建元数据）
→ draft 不读 group-0 视图；**draft 组块行绝不改写**（`_compressible_gids` 默认 {0}，`*_SPEC_COMPRESS_GIDS` 可覆盖）；
spec 下压缩默认开启（v0.2 三件套），`*_DISABLE_SPEC=1` 为紧急开关。

## 4. 包结构（§2.4 交付形态）

```
kvpress-ascend/  SqueezeAttention-ascend/
  pyproject.toml setup.py <pkg>.pth        # setup.py build_py 把 .pth 拷进 wheel 根
  <pkg>/  __init__.py(env 门控+apply) envs.py log.py registry.py engine.py
          core/  events.py overrides.py state.py kv_readers.py block_selection.py   (kvpress)
          core/  calibration.py drop.py                                              (squeeze)
          presses/ base/scorer/decoding/snapkv/streaming_llm/h2o/pyramidkv/knorm/tova (kvpress)
          integration/ input_override.py worker_patch.py scheduler_patch.py          (kvpress)
          integration/ layer_hooks.py worker_patch.py                                (squeeze)
          simulate/ fake_objects.py debug_runner.py __main__.py
  tests/  README.md RISK_REGISTER.md
```

## 5. 关键 env（用户启动即用）

- 门控：`export kvpress=1` / `export squeeze=1`（别名 `KVPRESS_ASCEND_ENABLE` / `SQZ_ASCEND_ENABLE`）
- kvpress：`KVPRESS_ASCEND_PRESS=SnapKV` `KVPRESS_ASCEND_RATIO=0.5` `KVPRESS_ASCEND_LOG=1`
  `KVPRESS_ASCEND_LOG_CORE=1` `KVPRESS_ASCEND_MID_PREFILL=1`（默认，BUDGET=16384/REFRESH=16384）
  `KVPRESS_ASCEND_MIN_TOKENS=1024` `KVPRESS_ASCEND_START_SIZE=32` `KVPRESS_ASCEND_TARGET_SIZE=1024`
  `KVPRESS_ASCEND_INTERVAL=512` `KVPRESS_ASCEND_SPEC_COMPRESS_GIDS=0` `KVPRESS_ASCEND_DISABLE_SPEC=0`
- squeeze：`SQZ_ASCEND_INI_SIZE=0.21` `SQZ_ASCEND_KV_CLASS3=0.08` `SQZ_ASCEND_START_SIZE=4`
  `SQZ_ASCEND_DROP_INTERVAL=1`（窗口超限即 drop，每步一次）`SQZ_ASCEND_LOG=1` `SQZ_ASCEND_LOG_CORE=1`
- 共存：`KV_ASCEND_OWNER`（.pth 名字序，kvpress 先装为 owner）；`*_POLICY=primary|defer`
- 调试：`*_DRY_RUN=1`（只算不改写）、`*_STEP_LOG=1`（每步心跳，默认开）

## 6. 测试契约（workbench compression-tests 全绿为准）

- `kvpress_ascend.presses.build_press` / `PressInput`/`kept_block_ids`/`stats["compressed"]`
- `kvpress_ascend.core.events`（KVPressEventBag picklable、attach_events、read_events、build_compression_event）
- `kvpress_ascend.core.overrides`（RequestOverride、effective_base_before_step、build_request_overrides、
  build_effective_slot_positions、clamp_seq_len_to_capacity、effective_seq_len、blocks_needed_for）
- `kvpress_ascend.core.state.RequestStateStore`；`core.kv_readers`（gather_dense_keys/key_norm_scores）
- `kvpress_ascend.integration.input_override`（set/clear/active_overrides、assert_overrides_consumed、
  make_patched_prepare_inputs、_clamp_positions_to_capacity、_validate_block_table_bounds）
- `kvpress_ascend.integration.worker_patch`（KVPressModelRunner、_rewrite_row、_row_block_ids、
  _resolve_group_tables、_detect_spec_decode、_trim_stale_new_block_ids）
- `kvpress_ascend.integration.scheduler_patch.apply_compression_events`
- `kvpress_ascend.simulate.fake_objects`（FakeBlockTable/FakeRequest/FakeSchedulerOutput/FakeInputBatch/
  FakeMultiGroupBlockTable/FakeBlockPool/FakeScheduler/FakeSingleTypeManager）
- `kvpress_ascend.simulate.debug_runner`（FakeBaseRunner、_make_scenario）
- `squeezeattention_ascend.core.calibration`（calibrate_windows/cluster_layers/layer_mean_scores/
  global_window/compute_layer_windows）、`core.drop`、`integration.layer_hooks.HiddenSimilarityScorer`、
  `integration.worker_patch.SqueezeModelRunnerProxy`、`simulate.debug_runner._make_scenario`、
  `simulate.fake_objects`、`envs.SqueezeConfig`
- L2 步骤驱动不变量 I1-I5（step_driver.py 直接驱动真实 proxy）
- 沙箱 s01-s05（run_sandbox.py 全 PASS，exit 0）

## 7. TODO 清单

- [x] T1 骨架：两包 pyproject/setup/.pth/__init__(门控)/envs/log/registry
- [x] T2 kvpress core：events/overrides/state/kv_readers/block_selection
- [x] T3 kvpress presses：base/scorer/decoding/snapkv/streaming_llm/h2o/pyramidkv/knorm/tova + build_press
- [x] T4 kvpress integration：input_override / worker_patch(KVPressModelRunner) / scheduler_patch / engine
- [x] T5 kvpress simulate：fake_objects / debug_runner / __main__ CLI
- [x] T6 squeeze core：calibration / drop
- [x] T7 squeeze integration：layer_hooks / worker_patch(SqueezeModelRunnerProxy) / engine
- [x] T8 squeeze simulate：fake_objects / debug_runner / __main__ CLI
- [x] T9 两包自带 tests（kvpress 30 项 / squeeze 20 项，`python -m <pkg>.simulate --suite` 全绿）
- [x] T10 workbench run_tests.py 全绿（**115/115**）+ 修 bug（G24 假块 id、行返回类型、事件列表兜底、
      非张量读取、H2O import、spec gate 日志时机、squeeze 均匀窗口降级、compose 桥与单驱逐、重复校准）
- [x] T11 沙箱 run_sandbox.py **5/5 PASS，exit 0**
- [x] T12 README（两包 + 顶层）+ RISK_REGISTER（两包）+ 安装链路验证（wheel 根 .pth / 零导入子进程 /
      gate-on 无 vllm 优雅降级）+ 两包 git 仓库已初始化提交（待用户 GitHub 链接后 push）

## 交付后状态

- 两个包目录 `kvpress-ascend/`、`SqueezeAttention-ascend/` 可直接 `pip install .`；
  env 门控 `export kvpress=1` / `export squeeze=1`；双工具同开默认 compose（squeeze 出预算、
  kvpress 唯一驱逐），显式 `*_POLICY=primary|defer` 退出 compose。
- vllm-ascend 源码零改动（本会话未写入任何文件，`find vllm_ascend -newer PLAN_AND_TODO.md` 为空）。
- 待用户上真机二次验证：按两包 RISK_REGISTER.md 真机核对清单逐项销项（MTP acceptance、KV 显存下降、
  CORE 心跳、精度 A/B、npu-smi / dmesg）。

## v0.3.1 修复轮（2026-08-21 真机反馈，技能 §3.1b 固化）

用户真机日志：`step_events=0 completed=0 skipped=0 hit=0` 永久、KV usage 98.8% 无驱逐、
squeeze 日志缺失。四类根因与修复（bug-catalog F1-F4）：

- **F1 prefill_len 懒回填**：真机 worker 的 `requests` 镜像在 base `_update_states` 期间才填充，
  注册时解析 prefill_len=0 且从不回填 → 所有触发 `plen<=0` 短路。修复：每步对 `prefill_len<=0`
  重解析（runner.requests → `input_batch.num_prompt_tokens`），新增 `skipped_no_prefill_len` 计数。
- **F2 hit=0**：探针未接线。修复：worker_proxy/input_override/scheduler_reclaim 补 mark_hit。
- **F3 完成重锚定容量钳制**：PressInput.total_tokens = min(参考长度, 行容量 len(row)×bs)；
  mid-prefill 后完成压缩按物理行钳制（cache 保持有界）。
- **F4 双工具默认 compose**：两 gate 同开且无显式 policy → 默认 compose（不再静默让位，
  让位打 INFO 原因）；compose 检测要求对方 proxy 真实存在（单 proxy 链不 defer）。

回归测试：`test_l1_real_machine_backfill`（两包）、`test_seam_hit_counters`、
`test_mid_prefill_anchors_then_completion_reanchors`、`test_default_compose_with_mid_prefill`。
验证：workbench 115/115、沙箱 5/5 PASS、自测 34+22；wheel 0.3.1 安装链路验证通过。
