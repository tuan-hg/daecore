"""List agent memory files and preserve evidence of anything the scan could not judge."""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

from daecore import file_probe
from daecore._walk_scratch import WINDOW
from daecore.filesystem_walk import (
    TraversalIncompleteError,
    TraversalLimits,
    TraversedFile,
    logical_path,
    physical_path,
    resolved_logical_path,
    walk_files,
)
from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES
from daecore.memory.native_import.contracts import (
    NativeMemoryFile,
    NativeMemorySource,
)
from daecore.memory.native_import.store_rules import store_files
from daecore.workspace.identity import root_key


@dataclass
class DiscoveryBudget:
    files: int
    directories: int

    @classmethod
    def production(cls):
        limits = TraversalLimits.production()
        return cls(limits.files, limits.directories)

    def consume(self, path: Path, *, files: int = 0, directories: int = 0) -> None:
        self.files -= files
        self.directories -= directories
        if self.files < 0 or self.directories < 0:
            kind = 'file' if self.files < 0 else 'directory'
            raise OSError(f'native discovery {kind} budget exhausted: {path}')


def refresh_native_memory_source(
    source: NativeMemorySource,
    *,
    budget: DiscoveryBudget | None = None,
) -> NativeMemorySource:
    """Read one source's current files immediately before import."""
    scan = _FolderScan(source)
    if scan.root is None:
        return replace(
            source, files=(), readable=False, scan_complete=False,
            withdrawal_safe=False, blocked_files=(), outside_links=(), unrecognized=(),
        )
    budget = budget or DiscoveryBudget.production()
    traversal = walk_files(
        source.path, recursive=True, skip_dirs=scan.store.skipped_dirs, containment_root=scan.root,
        limits=TraversalLimits(files=max(1, budget.files), directories=max(1, budget.directories)),
        defer_file_identity=True,
    )
    report = traversal.report
    if report.error and report.error.startswith('Traversal'):
        # A refused walk still reports the number of distinct targets reached before the limit.
        targets = {os.path.normcase(str(resolved_logical_path(item.path))) for item in traversal.files}
        raise TraversalIncompleteError(replace(report, files_returned=len(targets)), source=source.path)
    budget.consume(source.path, files=report.files_seen, directories=report.directories_seen)
    scan.complete = report.complete
    for issue in report.issues:
        scan.issue(issue)
    for target in _targets(traversal.files):
        scan.include(target)
    return scan.result()


@dataclass(frozen=True, slots=True)
class _Target:
    item: TraversedFile
    resolved: Path | None
    size: int | None = None


def _ordinary(folder):
    if os.name != 'nt':
        return {}
    from daecore._windows_directory import ordinary_files

    return ordinary_files(str(physical_path(folder)), WINDOW)


def _inspect(item, listed):
    path = item.path
    try:
        if listed is not None:
            # A replacement or a link needs a fresh target check, even if its name is unchanged.
            current = file_probe.path_stat(path, follow_symlinks=False)
            if current is None:
                return None
            if _same_file(current, listed):
                return _Target(item, logical_path(path), current.st_size)
        if file_probe.path_is_file(path):
            return _Target(item, safe_resolve(path))
    except OSError:
        return _Target(item, None)
    return None


def _same_file(current, listed):
    return (stat.S_ISREG(current.st_mode)
            and not current.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            and (current.st_dev, current.st_ino) == (listed.st_dev, listed.st_ino))


def _targets(files):
    # The walker picks the first spelling in encounter order, then sorts those spellings for import.
    distinct = {}
    for folder, entries in groupby(files, key=lambda item: item.path.parent):
        ordinary = _ordinary(folder)
        for item in entries:
            target = _inspect(item, ordinary.get(item.path.name))
            if target is not None:
                resolved = target.resolved or resolved_logical_path(item.path)
                distinct.setdefault(os.path.normcase(str(resolved)), target)
    return sorted(distinct.values(), key=lambda target: target.item.rel_path)


class _FolderScan:
    def __init__(self, source):
        self.source = source
        self.store = store_files(source.kind, source.path)
        self.root = safe_resolve(source.path)
        self.items: list[NativeMemoryFile] = []
        self.blocked: list[Path] = []
        self.outside: list[Path] = []
        self.unrecognized: set[str] = set()
        self.seen: set[str] = set()
        self.readable = True
        self.complete = True

    def issue(self, issue):
        root_issue = issue.rel_path in {'', '.'}
        path = self.source.path / issue.rel_path
        if issue.kind == 'outside' and not (issue.affects_completeness or root_issue):
            self._outside_link(path)
        elif issue.affects_completeness or issue.kind == 'outside':
            self._unreadable(path)
            if root_issue:
                self.readable = False

    def _unreadable(self, path):
        self.complete = False
        self.blocked.append(path)

    def _outside_link(self, path):
        self.blocked.append(path)
        self.outside.append(path)

    def include(self, target):
        path = target.resolved
        if path is None:
            self._unreadable(Path(os.path.abspath(target.item.path)))
            return
        if not _is_within(path, self.root):
            if is_importable_native_memory_file(self.source, target.item.path):
                self._outside_link(Path(os.path.abspath(target.item.path)))
            return
        key = root_key(path)
        if key in self.seen:
            return
        self.seen.add(key)
        parts = path.relative_to(self.root).parts
        if any(part in self.store.skipped_dirs for part in parts[:-1]):
            return
        label = self.store.memory(parts)
        if label is not None:
            self._memory(path, label, target.size)
        elif parts[-1] not in self.store.known_files:
            self.unrecognized.add(f'{parts[0]}/' if len(parts) > 1 else parts[0])

    def _memory(self, path, label, size):
        try:
            if size is None:
                size = path.stat().st_size
        except OSError:
            self._unreadable(path)
            return
        if size > MAX_NATIVE_MEMORY_BYTES:
            self.blocked.append(path)
        else:
            self.items.append(NativeMemoryFile(path=path, basename=path.name, prefix=label))

    def result(self):
        return replace(
            self.source, files=tuple(self.items), readable=self.readable, scan_complete=self.complete,
            withdrawal_safe=self.readable, blocked_files=tuple(self.blocked),
            outside_links=tuple(self.outside), unrecognized=tuple(sorted(self.unrecognized)),
        )


def is_importable_native_memory_file(source: NativeMemorySource, path: Path | str) -> bool:
    """Return true if ``path`` holds memory in this source's store."""
    relative = _parts_below(source.path, path)
    if relative is None:
        return False
    store = store_files(source.kind, source.path)
    if any(part in store.skipped_dirs for part in relative[:-1]):
        return False
    return store.memory(relative) is not None


def _parts_below(root: Path, path: Path | str) -> tuple[str, ...] | None:
    """Path parts of ``path`` beneath ``root``, compared as text without touching the disk."""
    try:
        relative = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    except ValueError:  # Windows: another drive.
        return None
    parts = Path(relative).parts
    if not parts or parts[0] in {os.curdir, os.pardir}:
        return None
    return parts


def safe_resolve(path: Path) -> Path | None:
    try:
        return logical_path(path.resolve(strict=True))
    except OSError:
        return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
