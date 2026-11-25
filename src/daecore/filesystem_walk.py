"""Bounded, deterministic filesystem traversal.

The traversal keeps Windows extended-length paths internal while exposing
stable logical paths to callers.  Convention discovery and declared recursive
sources share this implementation so they cannot disagree about which files
exist or whether enumeration completed.
"""
from __future__ import annotations

import os
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text

# Safety limits, not eligibility rules: crossing one makes the traversal
# incomplete and callers must refuse publication. Cost grows with the folders
# listed: discovery over a real 553,952-file, 71,843-folder tree took about
# 12 s with the folders in the disk cache and peaked near 53 MB.
MAX_TRAVERSAL_FILES = 1_000_000
MAX_TRAVERSAL_DIRECTORIES = 500_000

# Intrinsic safety boundaries shared by every intake path: VCS metadata and
# Daecore's own mutable workspace state. Never configurable, never negatable
# by ignore policy, and declared sources cannot resolve into them.
INTRINSIC_SKIP_DIRS: frozenset[str] = frozenset({
    '.git',
    '.svn',
    '.hg',
    '.bzr',
    '.jj',
    '.daecore',
})

_WINDOWS_EXTENDED_PREFIX = '\\\\?\\'
_WINDOWS_UNC_PREFIX = '\\\\?\\UNC\\'


@dataclass(frozen=True)
class TraversalLimits:
    """Maximum work one traversal may accept as complete."""

    files: int
    directories: int

    @classmethod
    def production(cls) -> TraversalLimits:
        return cls(
            files=MAX_TRAVERSAL_FILES,
            directories=MAX_TRAVERSAL_DIRECTORIES,
        )


@dataclass(frozen=True)
class TraversalIssue:
    """One skipped or unreadable path observed during traversal.

    ``kind`` says what the walk knows about the path: ``unlisted``, a folder that exists but could not be
    listed; ``unexamined``, an entry whose details could not be read; ``hole``, a folder holding a name that
    cannot be encoded; ``pruned``, a folder a rule or the caller's policy left out; ``outside``, a link leading
    out of the boundary; ``cycle``, a link back to a folder above it; ``limit`` and ``cancelled``, where the walk
    stopped.
    """

    rel_path: str
    reason: str
    affects_completeness: bool
    kind: str = ''


@dataclass(frozen=True)
class TraversedFile:
    """One physical file plus its logical path below the traversal root."""

    path: Path
    rel_path: str


@dataclass(frozen=True)
class TraversalReport:
    """Completeness and bounded-work evidence for one traversal."""

    complete: bool
    directories_seen: int
    files_seen: int
    files_returned: int
    issues: tuple[TraversalIssue, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class TraversalResult:
    """Deterministic files and their enumeration receipt."""

    files: tuple[TraversedFile, ...]
    report: TraversalReport


class TraversalIncompleteError(OSError):
    """Raised when an authoritative declared-source traversal is incomplete."""

    def __init__(self, report: TraversalReport, *, source: Path | str | None = None):
        self.report = report
        detail = report.error or 'filesystem traversal incomplete'
        if source is not None:
            detail = f'{source}: {detail}'
        super().__init__(
            f'{detail}; directories={report.directories_seen:,}, '
            f'files={report.files_seen:,}, returned={report.files_returned:,}'
        )


def logical_path(path: Path | str) -> Path:
    """Strip a Windows extended-length prefix without touching the filesystem."""

    text = os.fspath(path)
    if os.name != 'nt':
        return Path(text)
    if text.startswith(_WINDOWS_UNC_PREFIX):
        return Path('\\\\' + text[len(_WINDOWS_UNC_PREFIX):])
    if text.startswith(_WINDOWS_EXTENDED_PREFIX):
        return Path(text[len(_WINDOWS_EXTENDED_PREFIX):])
    return Path(text)


def physical_path(path: Path | str) -> Path:
    """Return an absolute path that can reach long files on Windows."""

    text = os.path.abspath(os.fspath(logical_path(path)))
    if os.name != 'nt' or text.startswith(_WINDOWS_EXTENDED_PREFIX):
        return Path(text)
    if text.startswith('\\\\'):
        return Path(_WINDOWS_UNC_PREFIX + text[2:])
    return Path(_WINDOWS_EXTENDED_PREFIX + text)


def resolved_logical_path(path: Path | str) -> Path:
    """Resolve aliases while returning a prefix-free path for identity/output."""

    resolved = os.path.realpath(os.fspath(physical_path(path)))
    return Path(os.path.abspath(os.fspath(logical_path(resolved))))


def logical_relative_path(path: Path | str, root: Path | str) -> str:
    """Return a resolved, prefix-free POSIX path below ``root``."""

    resolved = resolved_logical_path(path)
    root_resolved = resolved_logical_path(root)
    return resolved.relative_to(root_resolved).as_posix()


def usable_path(path: Path | str) -> Path:
    """Use ordinary paths when safe and extended paths only when required."""

    logical = logical_path(path)
    if os.name == 'nt' and len(str(logical)) >= 260:
        return physical_path(logical)
    return logical


def _normal_name(name: str) -> str:
    return os.path.normcase(name) if os.name == 'nt' else name


def _identity(physical: str) -> tuple[int, int] | str:
    """A directory's identity from its physical path, so aliases collapse."""
    try:
        info = os.stat(physical, follow_symlinks=True)
    except OSError:
        return _normal_name(str(resolved_logical_path(physical)))
    return info.st_dev, info.st_ino


def _resolved_path_identity(path: Path | str) -> str:
    """Collapse path aliases without collapsing distinct hardlink names."""

    return _normal_name(str(resolved_logical_path(path)))


def _resolves_within(path: Path | str, boundary: str) -> bool:
    """Whether ``path`` resolves inside ``boundary``, a normalized resolved path."""
    candidate = _normal_name(str(resolved_logical_path(path)))
    try:
        return os.path.commonpath((candidate, boundary)) == boundary
    except ValueError:
        return False


def _leads_elsewhere(entry: os.DirEntry) -> bool:
    """Whether a listed directory is a link or another reparse point.

    Only such a directory can resolve outside the folder that lists it; the
    answer comes from the listing itself, so ordinary folders cost nothing.
    """
    try:
        if entry.is_symlink():
            return True
        if os.name == 'nt':
            attributes = entry.stat(follow_symlinks=False).st_file_attributes
            return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return True
    return False


def _report_path(rel_path: str) -> str:
    return rel_path or '.'


def walk_files(
    root: Path,
    *,
    recursive: bool,
    max_depth: int | None = None,
    skip_dirs: frozenset[str] = frozenset(),
    containment_root: Path | None = None,
    limits: TraversalLimits | None = None,
    should_descend: Callable[[str], bool] | None = None,
    directory_prune_reason: Callable[[str], str | None] | None = None,
    keep_file: Callable[[str], bool] | None = None,
    cancelled: Callable[[], bool] | None = None,
    preserve_aliases: bool = False,
) -> TraversalResult:
    """Walk files below ``root`` with deterministic ordering and a receipt.

    Directory aliases are followed only while their resolved target remains
    inside ``containment_root``.  File and directory identities prevent aliases
    or junction cycles from multiplying results. ``directory_prune_reason``
    applies caller policy before descent and records its returned reason as a
    non-completeness issue; ``should_descend`` remains a silent search-pruning
    predicate for paths that cannot match a requested pattern. ``keep_file``
    receives each visited file's relative path and decides whether the result
    holds it; every visited file still counts toward ``files_seen`` and the
    safety limits, so a caller that needs few files holds only those.
    ``cancelled`` interrupts enumeration with an incomplete receipt. Name
    inventories use ``preserve_aliases`` to keep each eligible lexical path;
    that mode prunes ancestor cycles instead of every repeated directory.
    """

    limits = limits or TraversalLimits.production()
    if limits.files < 1 or limits.directories < 1:
        raise ValueError('traversal limits must be positive')

    root_logical = resolved_logical_path(root)
    root_physical = physical_path(root_logical)
    boundary = _normal_name(str(resolved_logical_path(containment_root or root_logical)))
    normalized_skips = {_normal_name(name) for name in skip_dirs}
    if max_depth is not None and max_depth < 0:
        raise ValueError('maximum traversal depth cannot be negative')
    # Each entry: physical path, path below the root, depth, and whether the
    # folder may resolve elsewhere. Folders below a checked folder stay inside
    # it unless they are links themselves, so only the root and links resolve.
    stack = [(str(root_physical), '', 0, True, frozenset())]
    visited_dirs: set[tuple[int, int] | str] = set()
    visited_files: set[tuple[int, int] | str] = set()
    files: list[TraversedFile] = []
    issues: list[TraversalIssue] = []
    directories_seen = 0
    files_seen = 0
    error: str | None = None

    def stopped(rel_path: str) -> bool:
        nonlocal error
        if cancelled is None or not cancelled():
            return False
        error = 'TraversalCancelled'
        issues.append(TraversalIssue(_report_path(rel_path), 'traversal cancelled', True, 'cancelled'))
        return True

    while stack:
        current_physical, current_rel, current_depth, may_lead_elsewhere, ancestors = stack.pop()
        if stopped(current_rel):
            break
        if may_lead_elsewhere and not _resolves_within(current_physical, boundary):
            issues.append(TraversalIssue(
                rel_path=_report_path(current_rel),
                reason='resolves outside traversal boundary (symlink/junction)',
                affects_completeness=False,
                kind='outside',
            ))
            continue

        directory_identity = _identity(current_physical)
        if preserve_aliases and directory_identity in ancestors:
            issues.append(TraversalIssue(_report_path(current_rel), 'directory alias cycle', False, 'cycle'))
            continue
        if not preserve_aliases and directory_identity in visited_dirs:
            continue
        if preserve_aliases:
            ancestors = ancestors | {directory_identity}
        else:
            visited_dirs.add(directory_identity)
        directories_seen += 1
        if directories_seen > limits.directories:
            error = 'TraversalDirectoryLimitExceeded'
            issues.append(TraversalIssue(
                rel_path=_report_path(current_rel),
                reason=(
                    f'directory safety limit exceeded ({limits.directories:,})'
                ),
                affects_completeness=True,
                kind='limit',
            ))
            break

        try:
            with os.scandir(current_physical) as iterator:
                entries = []
                for entry in iterator:
                    if stopped(current_rel):
                        break
                    if len(entries) >= limits.files + limits.directories:
                        error = 'TraversalEntryLimitExceeded'
                        break
                    try:
                        entry.name.encode('utf-8')
                    except UnicodeError:
                        # A hole in this folder's listing; its other names are still listed.
                        error = error or 'TraversalNameEncodingError'
                        issues.append(TraversalIssue(_report_path(current_rel), 'a name that cannot be encoded',
                                                     True, 'hole'))
                        continue
                    entries.append(entry)
                if error in {'TraversalEntryLimitExceeded', 'TraversalCancelled'}:
                    issues.append(TraversalIssue(
                        rel_path=_report_path(current_rel),
                        reason=error, affects_completeness=True,
                        kind='limit' if error == 'TraversalEntryLimitExceeded' else 'cancelled',
                    ))
                    break
                entries.sort(key=lambda entry: (_normal_name(entry.name), entry.name))
        except OSError as exc:
            error = error or exception_text.type_name(exc)
            issues.append(TraversalIssue(
                rel_path=_report_path(current_rel),
                reason=f'unreadable: {exception_text.error_kind(exc)}',
                affects_completeness=True,
                kind='unlisted',
            ))
            continue

        child_directories = []
        for entry in entries:
            entry_rel = f'{current_rel}/{entry.name}' if current_rel else entry.name
            if stopped(entry_rel):
                break
            try:
                is_directory = entry.is_dir(follow_symlinks=True)
                is_file = (
                    False
                    if is_directory
                    else entry.is_file(follow_symlinks=True)
                )
            except OSError as exc:
                error = error or exception_text.type_name(exc)
                issues.append(TraversalIssue(
                    rel_path=entry_rel,
                    reason=f'unreadable: {exception_text.error_kind(exc)}',
                    affects_completeness=True,
                    kind='unexamined',
                ))
                continue

            if is_directory:
                if _normal_name(entry.name) in normalized_skips:
                    issues.append(TraversalIssue(
                        rel_path=entry_rel,
                        reason=f'matched skip-dir {entry.name!r}',
                        affects_completeness=False,
                        kind='pruned',
                    ))
                else:
                    descent_in_scope = (
                        recursive
                        and (max_depth is None or current_depth < max_depth)
                    )
                    policy_reason = (
                        directory_prune_reason(entry_rel)
                        if descent_in_scope
                        and directory_prune_reason is not None
                        else None
                    )
                    if policy_reason is not None:
                        issues.append(TraversalIssue(
                            rel_path=entry_rel,
                            reason=policy_reason,
                            affects_completeness=False,
                            kind='pruned',
                        ))
                    elif (
                        descent_in_scope
                        and (
                            should_descend is None
                            or should_descend(entry_rel)
                        )
                    ):
                        child_directories.append((
                            entry.path,
                            entry_rel,
                            current_depth + 1,
                            _leads_elsewhere(entry),
                            ancestors,
                        ))
                continue
            if not is_file:
                continue

            files_seen += 1
            if files_seen > limits.files:
                error = 'TraversalFileLimitExceeded'
                issues.append(TraversalIssue(
                    rel_path=entry_rel,
                    reason=f'file safety limit exceeded ({limits.files:,})',
                    affects_completeness=True,
                    kind='limit',
                ))
                break

            if keep_file is not None and not keep_file(entry_rel):
                continue
            if not preserve_aliases:
                file_identity = _resolved_path_identity(entry.path)
                if file_identity in visited_files:
                    continue
                visited_files.add(file_identity)
            files.append(TraversedFile(path=usable_path(entry.path), rel_path=entry_rel))

        # The stack is LIFO; reverse to visit the sorted first directory first.
        stack.extend(reversed(child_directories))
        if error in {'TraversalFileLimitExceeded', 'TraversalCancelled'}:
            break

    files.sort(key=lambda item: item.rel_path)
    issues.sort(key=lambda item: (item.rel_path, item.reason))
    report = TraversalReport(
        complete=error is None,
        directories_seen=directories_seen,
        files_seen=files_seen,
        files_returned=len(files),
        issues=tuple(issues),
        error=error,
    )
    return TraversalResult(files=tuple(files), report=report)


__all__ = [
    'MAX_TRAVERSAL_DIRECTORIES',
    'MAX_TRAVERSAL_FILES',
    'TraversalIncompleteError',
    'TraversalIssue',
    'TraversalLimits',
    'TraversalReport',
    'TraversalResult',
    'TraversedFile',
    'logical_path',
    'logical_relative_path',
    'physical_path',
    'resolved_logical_path',
    'usable_path',
    'walk_files',
]
