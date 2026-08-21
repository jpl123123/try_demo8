"""SqueezeAttention-ascend seam registry + heartbeat (same protocol as
kvpress-ascend; separate logger/registry per package)."""

from __future__ import annotations

import threading

from squeezeattention_ascend.log import log_core, log_step

EAGER_SEAMS = (
    "worker_proxy",
    "input_override",
    "layer_hooks",
    "scheduler_reclaim",
)


class Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._installed: dict[str, bool] = {}
        self._hits: dict[str, int] = {}
        self._counters: dict[str, int] = {}
        self._last_step = -1

    def declare(self, name: str) -> None:
        with self._lock:
            self._installed.setdefault(name, False)
            self._hits.setdefault(name, 0)

    def mark_installed(self, name: str) -> None:
        with self._lock:
            self._installed[name] = True

    def mark_hit(self, name: str) -> None:
        with self._lock:
            self._hits[name] = self._hits.get(name, 0) + 1

    def installed(self, name: str) -> bool:
        with self._lock:
            return bool(self._installed.get(name))

    def hits(self, name: str) -> int:
        with self._lock:
            return int(self._hits.get(name, 0))

    def bump(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + delta

    def counter(self, key: str) -> int:
        with self._lock:
            return int(self._counters.get(key, 0))

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def _snapshot(self):
        with self._lock:
            return dict(self._installed), dict(self._hits), dict(self._counters)

    def seams_summary(self) -> str:
        installed, hits, _ = self._snapshot()
        total = len(installed)
        n_installed = sum(1 for v in installed.values() if v)
        total_hits = sum(hits.values())
        failed = [name for name in EAGER_SEAMS if name in installed and not installed[name]]
        fail_part = f" FAIL={','.join(failed)}" if failed else ""
        return f"seams={n_installed}/{total} hit={total_hits}{fail_part}"

    def heartbeat(self, step: int, core: str | None = None) -> None:
        installed, _hits, counters = self._snapshot()
        with self._lock:
            if step == self._last_step:
                return
            self._last_step = step
        line = self.seams_summary()
        line += " " + " ".join(f"{k}={v}" for k, v in sorted(counters.items()))
        if core:
            line += " " + core
        log_step(f"step={step} {line}")


registry = Registry()
