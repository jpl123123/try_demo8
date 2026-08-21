"""Ascend 910B4 simulated real-machine verification profile.

不是硬件规格表——是"模拟真机验证"的边界画像：所有常量来自用户的实际
启动配置与历次真机事故日志（见 real_bugs.py），供沙箱场景构造触发条件、
以及真机二次验证时对照。硬件真实规格以真机 ``npu-smi info`` 为准。

算力约束（本沙箱运行环境：MacBook Pro M4 / 24GB，CPU-only）：
- 不加载任何模型权重、不 import vllm/vllm_ascend、不联网；
- 所有张量为 CPU 小张量；单场景峰值内存目标 < 100MB；
- 全场景运行目标 < 60s。
"""

from __future__ import annotations

# -- 来自用户 vllm serve 启动配置（原样保留的边界） ---------------------------
LAUNCH_BOUNDARIES = {
    "model": "/softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp",
    "served_model_name": "qwen3.5",
    "tensor_parallel_size": 4,
    "data_parallel_size": 1,
    "max_model_len": 262144,
    "max_num_batched_tokens": 4096,
    "max_num_seqs": 128,
    "gpu_memory_utilization": 0.9,
    "spec_decode": {"method": "qwen3_5_mtp", "num_speculative_tokens": 3, "enforce_eager": True},
    "async_scheduling": True,
    "prefix_caching": False,
    "cudagraph_mode": "FULL_DECODE_ONLY",
}

# -- 沙箱内模拟的 KV 布局（与 vllm-ascend v0.23.0 多组语义一致） --------------
SIM_KV = {
    "main_group_block_size": 16,   # 主模型 full-attention 组
    "draft_group_block_size": 8,   # MTP draft 组（独立块表/块大小）
    "spec_pad": LAUNCH_BOUNDARIES["spec_decode"]["num_speculative_tokens"] + 1,  # 4
    "sim_max_blocks": 2048,        # 物理块池上限（沙箱内存预算内）
    "sim_heads": 4,
    "sim_head_dim": 32,
}

# -- 历次事故的量化特征（真机核对时逐项对照） ---------------------------------
INCIDENT_FINGERPRINTS = {
    "BUG-001": {
        "symptom": "HCCL watchdog ERR02005 rank-3 崩溃 + Mean acceptance length: 1.00 / 0% draft 接受",
        "numbers": {"accepted": 0, "drafted": 288, "kv_usage": 0.057},
    },
    "BUG-002": {
        "symptom": "SLOT_POSITION_OOB: row=0 gid=0 max_pos=6916 capacity=6912（差值 = spec_pad）",
        "numbers": {"max_pos": 6916, "capacity": 6912, "delta": 4},
    },
    "BUG-003": {
        "symptom": "EngineCore reclaim references unknown blocks missing=[1728, 2617, 2618, 2619]",
        "numbers": {"missing": [1728, 2617, 2618, 2619]},
    },
}


def memory_budget_mb() -> int:
    """沙箱内存预算：进程 RSS 目标（M4/24GB 宿主完全可跑，含解释器+torch 运行时）。"""
    return 512
