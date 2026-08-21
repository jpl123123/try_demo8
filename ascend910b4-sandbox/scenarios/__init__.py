"""Sandbox scenarios package."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from report import ScenarioResult


def register() -> dict[str, Callable[[], ScenarioResult]]:
    """Import every scenario module and return id -> run() mapping.

    Scenario id is the ``sNN`` prefix of the module file name
    (``s01_hccl_watchdog_mtp.py`` -> ``s01``).
    """
    import importlib

    here = Path(__file__).resolve().parent
    out: dict[str, Callable[[], ScenarioResult]] = {}
    for path in sorted(here.glob("s*_*.py")):
        sid = path.name.split("_", 1)[0]
        module = importlib.import_module(f"scenarios.{path.stem}")
        out[sid] = module.run
    return out
