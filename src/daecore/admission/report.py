"""The receipt of one discovery pass: what it took, what it refused and why, gathered for review."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from daecore.admission.discovery import DiscoveryContentSnapshotStore, DiscoveryInventory
    from daecore.eligibility import ExcludedPath

Verdict = Literal['admit', 'reject']


@dataclass(frozen=True)
class FileVerdict:
    """One captured file's outcome, carrying its reason for the report.

    `stage` names what decided: `eligible` (discovery takes the file) or
    `extraction` (a native document whose text could not be extracted).
    """
    rel_path: str                 # POSIX, repo-root-relative
    verdict: Verdict
    stage: Literal['eligible', 'extraction']
    reason: str
    # Provenance: 'cascade' marks a discovery-lane admit; None for the declared
    # lane / non-discovery callers. Consumed by report/doctor/audit, not ranking.
    discovered_by: str | None = None


@dataclass(frozen=True)
class AdmissionReport:
    """Operator-reviewable outcome of a discovery pass."""
    root: Path
    admitted: tuple[FileVerdict, ...]
    rejected: tuple[FileVerdict, ...]
    walker_excluded: tuple[ExcludedPath, ...] = ()
    discovery_inventory: DiscoveryInventory | None = None
    content_snapshot_store: DiscoveryContentSnapshotStore | None = None

    @property
    def admitted_paths(self) -> tuple[str, ...]:
        return tuple(v.rel_path for v in self.admitted)
