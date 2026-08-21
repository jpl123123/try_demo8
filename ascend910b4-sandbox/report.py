"""Scenario result + report aggregation for the Ascend 910B4 sandbox."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScenarioResult:
    scenario_id: str
    title: str
    bug_id: str
    status: str  # PASS | WARN | FAIL
    checks: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    real_machine_check: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "bug_id": self.bug_id,
            "status": self.status,
            "checks": list(self.checks),
            "details": list(self.details),
            "real_machine_check": self.real_machine_check,
        }


def render_report(results: list[ScenarioResult], profile_note: str = "") -> str:
    lines = [
        "=" * 78,
        "Ascend 910B4 模拟真机验证沙箱 — Simulated Real-Machine Report",
        "=" * 78,
    ]
    if profile_note:
        lines.append(f"画像: {profile_note}")
    lines.append("")
    for result in results:
        mark = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}.get(result.status, "FAIL")
        lines.append(f"[{mark}] {result.scenario_id} {result.title}  (bug: {result.bug_id})")
        for check in result.checks:
            lines.append(f"      - {check}")
        for detail in result.details:
            lines.append(f"      ! {detail}")
        if result.real_machine_check:
            lines.append(f"      真机核对: {result.real_machine_check}")
        lines.append("")
    passed = sum(1 for r in results if r.status == "PASS")
    warned = sum(1 for r in results if r.status == "WARN")
    failed = sum(1 for r in results if r.status == "FAIL")
    lines.append("-" * 78)
    lines.append(f"总计: {passed} PASS / {warned} WARN / {failed} FAIL")
    lines.append("PASS = 沙箱内防护断言全过；WARN = 需真机确认项；FAIL = 必须修复后才能上真机。")
    return "\n".join(lines)


def save_json(results: list[ScenarioResult], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump([r.to_dict() for r in results], handle, ensure_ascii=False, indent=2)
