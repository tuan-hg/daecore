"""Read one native-memory folder as it is now: its memory files, and what could not be read."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import file_probe
from daecore.filesystem_walk import (
    TraversalIncompleteError,
    TraversalLimits,
    logical_path,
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
    store = store_files(source.kind, source.path)
    memory_dir = source.path
    root = safe_resolve(memory_dir)
    if root is None:
        return replace(
            source, files=(), readable=False, scan_complete=False,
            withdrawal_safe=False, blocked_files=(), outside_links=(), unrecognized=(),
        )
    items: list[NativeMemoryFile] = []
    readable = True
    complete = True
    withdrawal_safe = True
    blocked_files: list[Path] = []
    # Links out of the folder: never followed, so skipped until they change. Their earlier mirrors stay as blocked
    # files, and they leave the scan complete.
    outside_links: list[Path] = []
    unrecognized: set[str] = set()
    seen_files: set[str] = set()
    budget = budget or DiscoveryBudget.production()
    traversal = walk_files(memory_dir, recursive=True, skip_dirs=store.skipped_dirs, containment_root=root,
                           limits=TraversalLimits(files=max(1, budget.files), directories=max(1, budget.directories)))
    if traversal.report.error and traversal.report.error.startswith('Traversal'):
        # A truncated census must not look like deleted native memories or
        # authorize partial reconciliation. No source payload has been read.
        raise TraversalIncompleteError(traversal.report, source=memory_dir)
    budget.consume(memory_dir, files=traversal.report.files_seen, directories=traversal.report.directories_seen)
    complete = traversal.report.complete
    for issue in traversal.report.issues:
        root_issue = issue.rel_path in {'', '.'}
        outside = issue.reason.startswith('resolves outside')
        if outside and not (issue.affects_completeness or root_issue):
            blocked_files.append(memory_dir / issue.rel_path)
            outside_links.append(memory_dir / issue.rel_path)
        elif issue.affects_completeness or outside:
            complete = False
            blocked_files.append(memory_dir / issue.rel_path)
            if root_issue:
                readable = False
                withdrawal_safe = False
    for item in traversal.files:
        path = item.path
        try:
            is_file = file_probe.path_is_file(path)
        except OSError:
            complete = False
            # The inaccessible entry may be a directory. Preserve any mirrored
            # rows below it without making unrelated deletions ambiguous.
            blocked_files.append(Path(os.path.abspath(path)))
            continue
        if not is_file:
            continue
        resolved = safe_resolve(path)
        if resolved is None:
            complete = False
            blocked_files.append(Path(os.path.abspath(path)))
            continue
        if not _is_within(resolved, root):
            # An import-shaped symlink that escapes the source is skipped, and
            # is not evidence that a previously mirrored file at this lexical
            # path was deleted.
            if is_importable_native_memory_file(source, path):
                blocked_files.append(Path(os.path.abspath(path)))
                outside_links.append(Path(os.path.abspath(path)))
            continue
        resolved_key = root_key(resolved)
        if resolved_key in seen_files:
            continue
        seen_files.add(resolved_key)
        rel_parts = resolved.relative_to(root).parts
        if any(part in store.skipped_dirs for part in rel_parts[:-1]):
            continue
        label = store.memory(rel_parts)
        if label is None:
            if rel_parts[-1] not in store.known_files:
                # A folder counts once, however many files it holds.
                unrecognized.add(f'{rel_parts[0]}/' if len(rel_parts) > 1 else rel_parts[0])
            continue
        try:
            stat = resolved.stat()
        except OSError:
            complete = False
            blocked_files.append(resolved)
            continue
        if stat.st_size > MAX_NATIVE_MEMORY_BYTES:
            # Too large to read whole: its earlier mirrors stay as they are, and
            # the import names it as skipped without holding the source pending.
            blocked_files.append(resolved)
            continue
        items.append(NativeMemoryFile(
            path=resolved,
            basename=resolved.name,
            prefix=label,
        ))
    return replace(
        source,
        files=tuple(items),
        readable=readable,
        scan_complete=complete,
        withdrawal_safe=withdrawal_safe,
        blocked_files=tuple(blocked_files),
        outside_links=tuple(outside_links),
        unrecognized=tuple(sorted(unrecognized)),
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
