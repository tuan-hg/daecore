"""Pure repair-inbox projections used by discovery and presentation."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.assurance.repair.registry import RepairBinding


@dataclass(frozen=True, slots=True)
class RepairCandidate:
    binding: RepairBinding
    issue_key: str
    occurrence_id: str
    scope_ref: str
    reason_code: str | None
    existing_work_id: str | None = None


__all__ = ["RepairCandidate"]
