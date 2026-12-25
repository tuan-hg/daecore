"""What uninstall removes, the frozen intent it applies, and its structured notices and outcomes."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.security.key_material import KeyDeletionPlan


@dataclass
class UninstallItem:
    """One target-file removal action.

    `kind` selects the removal strategy:
        delete-file               — unlink a whole file whose ownership line names a sentinel
        json-remove-by-sentinel   — every marked JSON object
        json-remove-by-key        — marked objects and stamp-proven declared keys
        markdown-remove-section   — `<!-- daecore-setup:begin/end -->` section
        toml-remove-blocks        — `# _daecore_owned: <s>` blocks
    """

    target_path: Path
    kind: str
    sentinels: list[str] = field(default_factory=list)
    # Declared JSON pointers also permit exact stamp-proven markerless removal.
    json_paths: list[str] = field(default_factory=list)
    # For markdown: the section name in `MarkdownSectionEngine(section=...)`.
    md_section: str | None = None
    # Human-readable rationale shown in --dry-run output.
    rationale: str = ''
    # Concrete action resolved before approval. ``unresolved`` is accepted only
    # as a construction state; :func:`resolve_uninstall_plan` replaces it.
    planned_status: str = 'unresolved'
    planned_detail: str = ''
    preimage_exists: bool | None = None
    preimage_hash: str | None = None
    # SHA-256 of the content approved for removal from a shared file. None authorizes no new removal.
    reviewed_entry: str | None = None
    # The removal recipe above survives resolution and journal replay. Its
    # outcome is separate: publish payload bytes or unlink the target.
    payload: bytes | None = None
    unlink: bool = False


@dataclass
class UninstallReport:
    """Result of running an `UninstallItem`."""

    item: UninstallItem
    status: str  # 'removed' | 'noop' | 'skip' | 'warn' | 'deferred' | 'error'
    detail: str = ''


@dataclass(frozen=True)
class ApprovedUninstallPlan:
    items: tuple[UninstallItem, ...]
    dry_run: bool
    purge: bool
    system_home: Path
    frozen_record_count: int | None = None
    frozen_manifest_version: str | None = None
    frozen_manifest_created_at: str | None = None
    frozen_key_plan: KeyDeletionPlan | None = None
    frozen_store_targets: tuple[Path, ...] = ()


@dataclass(frozen=True)
class UninstallNotice:
    # A row's status, or ``now`` for work that starts, whose label the live row shows until the next.
    level: str
    label: str
    detail: str
    error_stream: bool = False
    persistent: bool = False
    fix: str | None = None


def starting(label: str) -> UninstallNotice:
    return UninstallNotice('now', label, '')


@dataclass(frozen=True)
class UninstallResult:
    success: bool
    detail: str
    refusal: dict | None = None
    # The runtime stayed for the waiting launcher, which removes it only after a success.
    runtime_left: bool = False
