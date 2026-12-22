"""Records shared by native-memory discovery, mapping and reconciliation."""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from daecore.memory.native_folders import FolderAbsence

DEFAULT_MIRROR_EPOCH_SEPARATION = timedelta(seconds=10)


@dataclass(frozen=True)
class NativeMemoryFile:
    """One importable native-memory file."""

    path: Path
    basename: str
    prefix: str


@dataclass(frozen=True)
class NativeMemoryChunk:
    """One passage of a native-memory file, as the importer stores it."""

    content: str
    index: int
    chunk_hash: str
    section_path: str | None = None
    # Length of the heading lines above the passage that open ``content``.
    header_length: int = 0
    # Where the passage's own words lie in the normalized file text, as UTF-8 byte offsets.
    words_start: int = 0
    words_end: int = 0


@dataclass(frozen=True)
class NativeMemorySource:
    """One physical directory belonging to a logical native source."""

    kind: str
    path: Path
    files: tuple[NativeMemoryFile, ...]
    consent_key: str
    # Origin-workspace attribution for imported records: the registered
    # workspace containing the source's project root, or None when the root
    # is unknown or unregistered (never an invented identity).
    workspace_id: str | None = None
    readable: bool = True
    scan_complete: bool = True
    # A complete scan is also authoritative for deletion by default. A known
    # per-file refusal can make the import incomplete without making unrelated
    # files unsafe to reconcile; blocked_files preserves only those rows.
    withdrawal_safe: bool | None = None
    blocked_files: tuple[Path, ...] = ()
    # The blocked files that are links leading out of the folder. Daecore never follows one, so it is skipped until
    # it changes, and the scan still counts as complete.
    outside_links: tuple[Path, ...] = ()
    # Items the store's rules neither read nor expect, named for the operator:
    # the first sign that a host changed where it keeps memory.
    unrecognized: tuple[str, ...] = ()
    # Claude can create one physical project directory for each cwd used inside
    # a workspace.  Those directories share one workspace-level consent unit,
    # while this key keeps same-named files in different directories distinct.
    segment_key: str = ''
    # Set once the folder is proved gone rather than merely out of reach.
    absence: FolderAbsence | None = None

    @property
    def provenance(self) -> str:
        return f'imported:{self.kind}'

    @property
    def withdrawal_authoritative(self) -> bool:
        safe = self.scan_complete if self.withdrawal_safe is None else self.withdrawal_safe
        return self.readable and safe

    @property
    def prefix_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.files:
            counts[item.prefix] = counts.get(item.prefix, 0) + 1
        return counts


@dataclass(frozen=True, slots=True)
class FileTarget:
    """One file of a connected source, and the names its memories are stored under."""

    source: NativeMemorySource
    item: NativeMemoryFile
    source_id: str
    path: str
    # The path within the source, which a move of its folder keeps.
    relative_path: str

    @classmethod
    def of(cls, source: NativeMemorySource, item: NativeMemoryFile, source_id: str) -> FileTarget:
        try:
            relative = item.path.relative_to(source.path).as_posix()
        except ValueError:
            relative = item.basename
        if source.segment_key:
            relative = f'{source.segment_key}/{relative}'
        return cls(source, item, source_id, str(item.path), relative)


@dataclass(frozen=True)
class SkippedItem:
    """A file or passage refused for its own content, such as its size, its text or a link out of its folder.

    Reading the same file again gives the same answer, so it stays refused until the file changes.
    """

    path: Path
    reason: str

    def __str__(self) -> str:
        return f'{self.path}: {self.reason}'


@dataclass
class NativeImportReport:
    """Aggregate result of one native-memory import pass."""

    sources_detected: int = 0
    sources_selected: int = 0
    files_seen: int = 0
    records_imported: int = 0
    records_updated: int = 0
    skipped_unchanged: int = 0
    # A refusal of a file's own content never makes the source pending or the
    # watcher retry, and the item's earlier mirrors stay.
    skipped: list[SkippedItem] = field(default_factory=list)
    records_withdrawn: int = 0
    # Accepted file versions written. A file can change while every passage stays as stored, as when two passages
    # swap places: its version is then written with no memory.
    files_written: int = 0
    # Folders that outlived the wait while another folder keeps the source going.
    left_folders: list[Path] = field(default_factory=list)
    records_pending_removal: int = 0
    # The source folders holding those records, each owed a second look.
    pending_removal_sources: set[Path] = field(default_factory=set)
    transient_unavailable_sources: int = 0
    # Folders proved gone and still inside their wait, with when each leaves.
    waiting_folders: dict[Path, float] = field(default_factory=dict)
    # Consent keys of sources whose every folder outlived the wait, for the
    # caller to retire.
    gone_sources: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # A file judged on this pass and its error, or None for a successful read,
    # a skip (reported separately) or a confirmed deletion.
    # Source-wide failures and unexamined files say nothing about a particular file.
    file_outcomes: dict[Path, str | None] = field(default_factory=dict)
    # Of the errors, those importing again cannot clear: each names what the user does instead.
    needs_user: list[str] = field(default_factory=list)
    # Telemetry only: files replayed with every chunk byte-unchanged, and the
    # milliseconds spent per stage (read, parse, compare, classify, write).
    # Neither value changes any import decision.
    unchanged_replays: int = 0
    stage_ms: dict[str, float] = field(default_factory=dict)

    def add_stage_ms(self, stage: str, elapsed_ms: float) -> None:
        self.stage_ms[stage] = self.stage_ms.get(stage, 0.0) + elapsed_ms

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time one stage; one that raises is not counted."""
        started = time.perf_counter()
        yield
        self.add_stage_ms(name, (time.perf_counter() - started) * 1000.0)

    def file_error(self, path: Path, reason: str) -> None:
        text = f'{path}: {reason}'
        self.errors.append(text)
        self.file_outcomes[path] = text

    @property
    def retry_helps(self) -> bool:
        """Another import can clear at least one problem without a user decision."""
        return bool(self.transient_unavailable_sources) or any(error not in self.needs_user for error in self.errors)

    @property
    def changed_records(self) -> int:
        return (
            self.records_imported
            + self.records_updated
            + self.records_withdrawn
        )

    @property
    def changes(self) -> int:
        """Memories written or withdrawn, and accepted file versions written."""
        return self.changed_records + self.files_written


@dataclass(frozen=True)
class NativeReconciliation:
    """Identity and timing evidence for one native-mirror observation pass."""

    epoch_id: str
    observed_at: datetime
    minimum_epoch_separation: timedelta = DEFAULT_MIRROR_EPOCH_SEPARATION
    positive_removed_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if not self.epoch_id.strip():
            raise ValueError('native reconciliation epoch id must not be empty')
        if self.observed_at.tzinfo is None:
            raise ValueError('native reconciliation observed_at must be timezone-aware')
        if self.minimum_epoch_separation.total_seconds() < 0:
            raise ValueError('native reconciliation separation must not be negative')
