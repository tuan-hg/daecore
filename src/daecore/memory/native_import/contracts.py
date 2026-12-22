"""Records shared by native-memory discovery, mapping and reconciliation."""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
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


class ClearedBy(StrEnum):
    """What can clear a problem an import met."""

    # Reading again may succeed.
    SYNC = 'sync'
    # A file's own content is refused, such as its size, its text or a link out of its folder. The same content
    # gives the same answer, so it is skipped with a warning and never makes its source pending.
    FILE_CHANGE = 'file_change'
    # Reading again finds the same: the reason names what the user does instead.
    USER = 'user'


@dataclass(frozen=True, slots=True)
class ImportProblem:
    """One thing an import could not do. Whoever meets it says what clears it, so no reader has to guess."""

    reason: str
    cleared_by: ClearedBy = ClearedBy.SYNC
    # The file or folder it belongs to, or None when it concerns a whole source.
    path: Path | None = None
    # The path is a connected folder that could not be read whole.
    folder: bool = False

    def __str__(self) -> str:
        return self.reason if self.path is None else f'{self.path}: {self.reason}'


@dataclass
class NativeImportReport:
    """Aggregate result of one native-memory import pass."""

    sources_detected: int = 0
    sources_selected: int = 0
    files_seen: int = 0
    records_imported: int = 0
    records_updated: int = 0
    skipped_unchanged: int = 0
    records_withdrawn: int = 0
    # Accepted file versions written. A file can change while every passage stays as stored, as when two passages
    # swap places: its version is then written with no memory.
    files_written: int = 0
    # Folders that outlived the wait while another folder keeps the source going.
    left_folders: list[Path] = field(default_factory=list)
    records_pending_removal: int = 0
    # The source folders holding those records, each owed a second look.
    pending_removal_sources: set[Path] = field(default_factory=set)
    # Folders proved gone and still inside their wait, with when each leaves.
    waiting_folders: dict[Path, float] = field(default_factory=dict)
    # Consent keys of sources whose every folder outlived the wait, for the
    # caller to retire.
    gone_sources: list[str] = field(default_factory=list)
    # Everything this pass could not do. A file or folder it names keeps its earlier memories.
    problems: list[ImportProblem] = field(default_factory=list)
    # The files and folders this pass read whole or proved gone.
    settled: set[Path] = field(default_factory=set)
    # Telemetry only: files replayed with every chunk byte-unchanged, and the
    # milliseconds spent per stage (read, verify, parse, compare, write).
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

    @property
    def failures(self) -> list[ImportProblem]:
        """The problems that leave a source incomplete."""
        return [problem for problem in self.problems if problem.cleared_by is not ClearedBy.FILE_CHANGE]

    @property
    def skipped(self) -> list[ImportProblem]:
        """The files refused for their own content, which leave their source current."""
        return [problem for problem in self.problems if problem.cleared_by is ClearedBy.FILE_CHANGE]

    @property
    def errors(self) -> list[str]:
        return [str(problem) for problem in self.failures]

    @property
    def cleared(self) -> set[Path]:
        """The paths this pass proved free of any earlier failure. A skipped file is one: its refusal is reported
        apart. A path it never examined is not."""
        return {*self.settled, *(item.path for item in self.skipped)} - {item.path for item in self.failures}

    @property
    def unreadable_folders(self) -> int:
        return sum(problem.folder for problem in self.problems)

    @property
    def retry_helps(self) -> bool:
        """Another import can clear at least one problem without a user decision."""
        return any(problem.cleared_by is ClearedBy.SYNC for problem in self.problems)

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
