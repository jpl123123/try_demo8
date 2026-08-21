"""SqueezeAttention-ascend self-check CLI.

    python -m squeezeattention_ascend.simulate --suite
    python -m squeezeattention_ascend.simulate --smoke
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback
from pathlib import Path


def _clear_env() -> None:
    # skill §4.4b / bug D5: clear BOTH packages' envs so compose tests cannot
    # leak kvpress knobs into later squeeze-only tests (and vice versa).
    for key in list(os.environ):
        if key.startswith(("SQZ_ASCEND_", "KVPRESS_ASCEND_")) or key in ("squeeze", "kvpress"):
            os.environ.pop(key, None)


def _discover() -> list[str]:
    here = Path(__file__).resolve().parent.parent / "selftests"
    return [f"squeezeattention_ascend.selftests.{p.stem}" for p in sorted(here.glob("test_*.py"))]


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
    print(f"SqueezeAttention-ascend selftests: {passed} passed, {failed} failed")
    for failure in failures[:20]:
        print(f"  FAIL {failure}")
    return 1 if failed else 0


def run_smoke() -> int:
    from squeezeattention_ascend.core.calibration import calibrate_windows
    from squeezeattention_ascend.core.drop import drop_block_ids

    result = calibrate_windows([[] for _ in range(12)], 12, 0.21, 0.08, 2048)
    assert result["windows"] == [round(0.21 * 2048)] * 12
    kept = drop_block_ids(list(range(64)), 16, 430, 4)
    assert kept and kept[-1] == 63
    print("SqueezeAttention-ascend smoke OK")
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
