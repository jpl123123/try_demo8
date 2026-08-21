#!/usr/bin/env python3
"""Ascend 910B4 模拟真机验证沙箱 — 入口。

用法（coding 完成后、上真机之前调用）：
    cd ~/.dsh/skills/vllm-ascend-debugging/workbench/ascend910b4-sandbox
    /opt/anaconda3/bin/python run_sandbox.py                 # 全场景
    /opt/anaconda3/bin/python run_sandbox.py --scenario s02  # 单场景
    /opt/anaconda3/bin/python run_sandbox.py --json report.json
    echo $?   # 0 = 全 PASS（可上真机）；1 = 有 FAIL（先修复）

算力约束：CPU-only、无模型加载、无 vllm import；峰值内存预算 < 100MB
（本机 M4 / 24GB 直接可跑）。
"""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _ensure_compression_tests_importable() -> None:
    """定位 workbench 回归套件（compression-tests）——多候选：
    技能目录 workbench 同级 → 当前工作目录（不预置任何具体项目路径）。"""
    candidates = [
        ROOT.parent / "compression-tests",           # 技能 workbench 布局
        Path.cwd() / "compression-tests",            # 当前工作区布局
    ]
    for resolved in candidates:
        if resolved.is_dir() and str(resolved) not in sys.path:
            sys.path.insert(0, str(resolved))
            return
    raise FileNotFoundError(
        f"compression-tests 未找到（尝试 {candidates}）；请从技能 workbench 或项目根运行"
    )


_ensure_compression_tests_importable()


def _ensure_packages_importable() -> None:
    """位置无关包解析：已 pip 安装 → KV_ASCEND_PKG_ROOT → cwd → 同级目录。"""
    import os

    candidates: list[Path] = []
    for name in ("KV_ASCEND_PKG_ROOT", "KVPRESS_ASCEND_PKG_DIR", "SQZ_ASCEND_PKG_DIR"):
        raw = os.environ.get(name)
        if raw:
            candidates.append(Path(raw))
    candidates += [Path.cwd(), ROOT.parent.parent, ROOT.parent.parent.parent]
    for pkg, pkg_dir in (("kvpress_ascend", "kvpress-ascend"), ("squeezeattention_ascend", "SqueezeAttention-ascend")):
        try:
            __import__(pkg)
            continue
        except ImportError:
            pass
        for candidate in candidates:
            pkg_root = candidate / pkg_dir
            if (pkg_root / pkg).is_dir() and str(pkg_root) not in sys.path:
                sys.path.insert(0, str(pkg_root))
            try:
                __import__(pkg)
                break
            except ImportError:
                continue
        else:
            raise ImportError(
                f"{pkg} 未安装也未找到；设置 KV_ASCEND_PKG_ROOT 指向包含两个包的目录"
            )


_ensure_packages_importable()

from report import render_report, save_json  # noqa: E402
from scenarios import register  # noqa: E402
from profile import LAUNCH_BOUNDARIES, memory_budget_mb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = None
    json_path = None
    if "--scenario" in argv:
        only = argv[argv.index("--scenario") + 1]
    if "--json" in argv:
        json_path = argv[argv.index("--json") + 1]

    started = time.perf_counter()
    runners = register()
    if only is not None:
        if only not in runners:
            print(f"unknown scenario {only!r}; available: {sorted(runners)}")
            return 2
        runners = {only: runners[only]}

    results = []
    for sid in sorted(runners):
        try:
            results.append(runners[sid]())
        except Exception as exc:  # noqa: BLE001
            from report import ScenarioResult

            results.append(ScenarioResult(
                scenario_id=sid, title=f"scenario {sid} raised", bug_id="?",
                status="FAIL", details=[f"{type(exc).__name__}: {exc}"],
            ))
    elapsed = time.perf_counter() - started
    # macOS: ru_maxrss 单位是字节；Linux 是 KB。
    peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak_mb = peak_bytes / (1024 * 1024)
    else:
        peak_mb = peak_bytes / 1024

    profile_note = (
        f"TP={LAUNCH_BOUNDARIES['tensor_parallel_size']} "
        f"num_spec={LAUNCH_BOUNDARIES['spec_decode']['num_speculative_tokens']} "
        f"max_model_len={LAUNCH_BOUNDARIES['max_model_len']} async={LAUNCH_BOUNDARIES['async_scheduling']}"
    )
    print(render_report(results, profile_note=profile_note))
    print(f"运行耗时 {elapsed:.1f}s | 峰值内存 {peak_mb:.0f}MB（预算 {memory_budget_mb()}MB）")
    if json_path:
        save_json(results, json_path)
        print(f"报告已存: {json_path}")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
