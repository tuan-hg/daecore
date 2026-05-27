"""Read-only setup drift audit."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SetupDriftReport:
    project_root: str
    issues: list[dict[str, str]]

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_root": self.project_root,
            "issue_count": self.issue_count,
            "issues": list(self.issues),
        }


def audit_setup_drift(
    project_root: Path,
    *,
    expected_relative_paths: list[str],
) -> SetupDriftReport:
    """Verify expected Daecore-owned setup targets still carry sentinels."""
    root = project_root.expanduser()
    issues: list[dict[str, str]] = []
    for rel in expected_relative_paths:
        path = root / rel
        if not path.exists():
            issues.append({
                "code": "missing_owned_target",
                "path": str(path),
                "detail": "expected Daecore-owned setup target is missing",
            })
            continue
        try:
            head = path.read_text(encoding="utf-8", errors="replace")[:4096]
        except OSError as exc:
            issues.append({
                "code": "unreadable_owned_target",
                "path": str(path),
                "detail": str(exc),
            })
            continue
        if "_daecore_owned" not in head:
            issues.append({
                "code": "missing_sentinel",
                "path": str(path),
                "detail": "target exists but lacks _daecore_owned sentinel",
            })
    return SetupDriftReport(project_root=str(root), issues=issues)


__all__ = ["SetupDriftReport", "audit_setup_drift"]
