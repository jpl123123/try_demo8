"""Seam registry + per-step heartbeat (skill §5.2, bug G16/G31).

- ``installed`` vs ``hit`` are separate: installed = the hook is mounted;
  hit = the wrapped code actually executed.
- Lazy seams (installed only after model load) are declared, not counted in
  the FAIL criterion — the heartbeat's ``FAIL=`` lists only eager seams.
- The lock is NON-reentrant and only guards the data snapshot; logging happens
  outside the lock (bug A1 / G10).
"""

from __future__ import annotations

import threading

from kvpress_ascend.log import log_core, log_step

EAGER_SEAMS = (
    "worker_proxy",
    "input_override",
    "scheduler_reclaim",
)


class Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._installed: dict[str, bool] = {}
        self._hits: dict[str, int] = {}
        self._counters: dict[str, int] = {}
        self._last_step = -1

    # -- seams ----------------------------------------------------------------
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

    # -- counters ---------------------------------------------------------------
    def bump(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + delta

    def counter(self, key: str) -> int:
        with self._lock:
            return int(self._counters.get(key, 0))

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    # -- summary ----------------------------------------------------------------
    def _snapshot(self) -> tuple[dict[str, bool], dict[str, int], dict[str, int]]:
        with self._lock:
            return dict(self._installed), dict(self._hits), dict(self._counters)

    def seams_summary(self) -> str:
        installed, hits, _counters = self._snapshot()
        total = len(installed)
        n_installed = sum(1 for v in installed.values() if v)
        total_hits = sum(hits.values())
        failed = [
            name for name in EAGER_SEAMS
            if name in installed and not installed[name]
        ]
        fail_part = f" FAIL={','.join(failed)}" if failed else ""
        return f"seams={n_installed}/{total} hit={total_hits}{fail_part}"

    def heartbeat(self, step: int, core: str | None = None) -> None:
        installed, _hits, counters = self._snapshot()
        with self._lock:
            if step == self._last_step:
                return  # one heartbeat per engine step (bug A9)
            self._last_step = step
        line = self.seams_summary()
        line += " " + " ".join(f"{k}={v}" for k, v in sorted(counters.items()))
        if core:
            line += " " + core
        log_step(f"step={step} {line}")


registry = Registry()
