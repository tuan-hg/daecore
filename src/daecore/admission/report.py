"""The outcome of an admission pass: one verdict per file, gathered for review."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from daecore.admission.discovery import DiscoveryContentSnapshotStore, DiscoveryInventory
    from daecore.eligibility import ExcludedPath

Verdict = Literal['admit', 'reject', 'unsure']


@dataclass(frozen=True)
class FileVerdict:
    """One file's admission decision, carrying its reason for the report.

    `stage` names the mechanism that decided: `stage1` (path and file-pattern
    checks), `stage2` (the fast selective student), `stage3` (the
    two-class prototype scorer), or `fail-open` (admitted because Stage 3 could
    not run: no embedder available, or the embedder raised). The retired
    `cold-start` value is gone -- the in-wheel prototype set is always
    present, so there is no too-few-docs branch to fall back on.
    """
    rel_path: str                 # POSIX, repo-root-relative
    verdict: Verdict
    stage: Literal['stage1', 'stage2', 'stage3', 'fail-open', 'extraction']
    reason: str
    confidence: float | None = None   # Student logit or prototype margin
    # Provenance: 'cascade' marks a discovery-lane admit; None for the declared
    # lane / non-discovery callers. Consumed by report/doctor/audit, not ranking.
    discovered_by: str | None = None


@dataclass(frozen=True)
class AdmissionReport:
    """Operator-reviewable outcome of an admission pass."""
    root: Path
    admitted: tuple[FileVerdict, ...]
    rejected: tuple[FileVerdict, ...]
    unsure: tuple[FileVerdict, ...]   # flagged admits (uncertain-band + fail-open), for review
    walker_excluded: tuple[ExcludedPath, ...] = ()
    discovery_inventory: DiscoveryInventory | None = None
    content_snapshot_store: DiscoveryContentSnapshotStore | None = None
    prototype_fingerprint: str | None = None
    embedder_fingerprint: str | None = None
    student_fingerprint: str | None = None
    student_error: str | None = None

    @property
    def admitted_paths(self) -> tuple[str, ...]:
        return tuple(v.rel_path for v in self.admitted)
