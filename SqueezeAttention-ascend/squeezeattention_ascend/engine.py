"""SqueezeAttention-ascend engine: installs all monkeypatches (fail-soft)."""

from __future__ import annotations

from squeezeattention_ascend.log import logger
from squeezeattention_ascend.registry import EAGER_SEAMS, registry


def install() -> bool:
    try:
        import vllm_ascend.ops.fused_moe.fused_moe  # noqa: F401 (bug G7 defuse)
    except Exception:  # noqa: BLE001
        pass

    for name in EAGER_SEAMS:
        registry.declare(name)

    try:
        from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
        from vllm_ascend.worker.worker import NPUWorker
    except Exception as exc:  # noqa: BLE001
        logger.info("SqueezeAttention-ascend idle: vllm_ascend not importable (%s: %s)",
                    type(exc).__name__, exc)
        return False

    patched: list[str] = []

    # -- 1. input override -----------------------------------------------------------
    try:
        if not getattr(NPUModelRunner, "_squeeze_ascend_prep_patched", False):
            from squeezeattention_ascend.integration.input_override import (
                make_patched_prepare_inputs,
                mark_prep_patch_installed,
            )

            original = NPUModelRunner._prepare_inputs
            NPUModelRunner._prepare_inputs = make_patched_prepare_inputs(original)
            NPUModelRunner._squeeze_ascend_prep_patched = True
            mark_prep_patch_installed()
            patched.append("input_override")
    except Exception as exc:  # noqa: BLE001
        logger.warning("SqueezeAttention-ascend: _prepare_inputs patch failed: %s: %s",
                       type(exc).__name__, exc)

    # -- 2. worker proxy -------------------------------------------------------------
    try:
        if not getattr(NPUWorker, "_squeeze_ascend_worker_patched", False):
            from squeezeattention_ascend.envs import SqueezeConfig
            from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy

            original_execute = NPUWorker.execute_model

            def _patched_execute(self, scheduler_output):
                runner = getattr(self, "model_runner", None)
                if runner is not None and not isinstance(runner, SqueezeModelRunnerProxy):
                    try:
                        self.model_runner = SqueezeModelRunnerProxy(
                            runner, SqueezeConfig.from_env()
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "SqueezeAttention-ascend: runner proxy install failed "
                            "(service keeps running unoptimised): %s: %s",
                            type(exc).__name__, exc,
                        )
                return original_execute(self, scheduler_output)

            NPUWorker.execute_model = _patched_execute
            NPUWorker._squeeze_ascend_worker_patched = True
            patched.append("worker_proxy")
    except Exception as exc:  # noqa: BLE001
        logger.warning("SqueezeAttention-ascend: worker proxy patch failed: %s: %s",
                       type(exc).__name__, exc)

    # -- 3. scheduler reclaim ----------------------------------------------------------
    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        if not getattr(Scheduler, "_squeeze_ascend_sched_patched", False):
            from squeezeattention_ascend.core.events import read_events
            from squeezeattention_ascend.integration.scheduler_patch import apply_compression_events

            original_update = Scheduler.update_from_output

            def _patched_update(self, scheduler_output, model_runner_output):
                registry.mark_hit("scheduler_reclaim")
                result = original_update(self, scheduler_output, model_runner_output)
                try:
                    events = read_events(model_runner_output, scheduler_output)
                    if events:
                        freed = apply_compression_events(self, events)
                        if freed:
                            logger.info(
                                "SqueezeAttention-ascend reclaim: freed %d blocks (%d events)",
                                freed, len(events),
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "SqueezeAttention-ascend: scheduler reclaim failed "
                        "(fail-soft): %s: %s",
                        type(exc).__name__, exc,
                    )
                return result

            Scheduler.update_from_output = _patched_update
            Scheduler._squeeze_ascend_sched_patched = True
            patched.append("scheduler_reclaim")
    except Exception as exc:  # noqa: BLE001
        logger.info("SqueezeAttention-ascend: scheduler patch skipped (%s: %s)",
                    type(exc).__name__, exc)

    for name in patched:
        registry.mark_installed(name)
    if patched:
        registry.bump("installs")
    return bool(patched)
