# kvpress-ascend + SqueezeAttention-ascend → vllm-ascend v0.23.0 适配交付

本工作区把两个 KV 压缩工具以 **monkeypatch 包**（不改动 `vllm-ascend-releases-v0.23.0` 一行源码）
适配到 vllm-ascend v0.23.0：

| 目录 | 说明 |
|---|---|
| `kvpress-ascend/` | kvpress（SnapKV/StreamingLLM/H2O/PyramidKV/Knorm/TOVA/Decoding）适配包 |
| `SqueezeAttention-ascend/` | SqueezeAttention（逐层预算 + sink/recent drop）适配包 |
| `kvpress-main/` `SqueezeAttention-main/` | 上游工具源码（只读参考，未修改） |
| `vllm-ascend-releases-v0.23.0/` | 目标引擎源码（**零改动**，`git diff` 为空） |
| `tri_3_5-fix-partial-rope-qwen35-v0.23.0/` | triattention 参考实现（物理 compact 路线 ground truth） |
| `PLAN_AND_TODO.md` | 机制分析 + 翻译设计 + 实施记录 |

## 安装与拉起（两目录内 `pip install .`）

```bash
cd kvpress-ascend && pip install .
cd SqueezeAttention-ascend && pip install .

export kvpress=1
export KVPRESS_ASCEND_PRESS=SnapKV
export KVPRESS_ASCEND_RATIO=0.5
export squeeze=1
export SQZ_ASCEND_INI_SIZE=0.21
export SQZ_ASCEND_KV_CLASS3=0.08
export KVPRESS_ASCEND_LOG=1
export SQZ_ASCEND_LOG=1
# 两个工具同时生效为默认行为（squeeze 出预算、kvpress 唯一驱逐）；
# 显式 policy 可退出 compose：KVPRESS_ASCEND_POLICY/SQZ_ASCEND_POLICY=primary|defer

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

## 验证状态（本机离线模拟，无 NPU）

- workbench 回归套件（compression-tests）：**115/115 通过**
- Ascend 910B4 模拟真机沙箱（run_sandbox.py）：**5/5 PASS，exit 0**（s01 HCCL watchdog 防护 /
  s02 SLOT_POSITION_OOB fail-soft / s03 unknown-blocks 回收竞态 / s04 MTP 0% acceptance 防护 /
  s05 心跳/seam 有效性）
- 各包自检：`python -m kvpress_ascend.simulate --suite`（30 项）、
  `python -m squeezeattention_ascend.simulate --suite`（20 项）
- 安装链路：`pip wheel` 成功、`.pth` 落在 wheel 根、未 export 零导入（子进程验证）、
  gate-on 无 vllm 环境优雅降级
- **待真机二次验证**：见两包 `RISK_REGISTER.md` 的真机核对清单（MTP acceptance、KV 显存下降、
  心跳 `[kvpress-ascend][CORE]` / `[squeeze-ascend][CORE]` 每推理出现、精度 A/B）
