"""kvpress-ascend self-check CLI.

    python -m kvpress_ascend.simulate --suite     # run the bundled selftests
    python -m kvpress_ascend.simulate --smoke     # quick L0 smoke
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback
from pathlib import Path


def _clear_env() -> None:
    # skill §4.4b / bug D5: clear BOTH packages' envs (compose cross-test hygiene).
    for key in list(os.environ):
        if key.startswith(("KVPRESS_ASCEND_", "SQZ_ASCEND_")) or key in ("kvpress", "squeeze"):
            os.environ.pop(key, None)


def _discover() -> list[str]:
    here = Path(__file__).resolve().parent.parent / "selftests"
    modules: list[str] = []
    for path in sorted(here.glob("test_*.py")):
        modules.append(f"kvpress_ascend.selftests.{path.stem}")
    return modules


def run_suite() -> int:
    passed = failed = 0
    failures: list[str] = []
    for module_name in _discover():
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            failures.append(f"{module_name}: import: {type(exc).__name__}: {exc}")
            continue
        tests = sorted(
            name for name in vars(module) if name.startswith("test_") and callable(getattr(module, name))
        )
        for name in tests:
            _clear_env()
            try:
                getattr(module, name)()
                passed += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.append(f"{module_name}.{name}: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=2)
    print(f"kvpress-ascend selftests: {passed} passed, {failed} failed")
    for failure in failures[:20]:
        print(f"  FAIL {failure}")
    return 1 if failed else 0


def run_smoke() -> int:
    from kvpress_ascend.core.overrides import blocks_needed_for, effective_base_before_step
    from kvpress_ascend.core.state import RequestState

    state = RequestState("r", 2048)
    state.apply_compression(1024, 2048, 1)
    assert effective_base_before_step(state, 2049) == 1025
    assert blocks_needed_for(1025, 16) == 65
    print("kvpress-ascend smoke OK")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--suite" in argv:
        return run_suite()
    if "--smoke" in argv:
        return run_smoke()
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
