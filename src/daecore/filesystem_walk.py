"""Bounded, deterministic filesystem traversal.

The traversal keeps Windows extended-length paths internal while exposing
stable logical paths to callers.  Convention discovery and declared recursive
sources share this implementation so they cannot disagree about which files
exist or whether enumeration completed.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text

# Safety limits, not eligibility rules: crossing one makes the traversal
# incomplete and callers must refuse publication. The walk holds every file
# it visits, so cost grows with the tree: discovery over a real 849,222-file,
# 187,504-directory tree took about five minutes and peaked near 1.9 GB.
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
    """One skipped or unreadable path observed during traversal."""

    rel_path: str
    reason: str
    affects_completeness: bool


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


def _identity(path: Path | str) -> tuple[int, int] | str:
    try:
        stat = os.stat(os.fspath(physical_path(path)), follow_symlinks=True)
    except OSError:
        return _normal_name(str(resolved_logical_path(path)))
    return stat.st_dev, stat.st_ino


def _resolved_path_identity(path: Path | str) -> str:
    """Collapse path aliases without collapsing distinct hardlink names."""

    return _normal_name(str(resolved_logical_path(path)))


def _is_within(path: Path | str, root: Path | str) -> bool:
    candidate = _normal_name(str(resolved_logical_path(path)))
    boundary = _normal_name(str(resolved_logical_path(root)))
    try:
        return os.path.commonpath((candidate, boundary)) == boundary
    except ValueError:
        return False


def _rel_for_report(path: Path | str, root: Path | str) -> str:
    candidate = Path(os.path.abspath(os.fspath(logical_path(path))))
    boundary = Path(os.path.abspath(os.fspath(logical_path(root))))
    try:
        return candidate.relative_to(boundary).as_posix()
    except ValueError:
        return candidate.as_posix()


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
    """

    limits = limits or TraversalLimits.production()
    if limits.files < 1 or limits.directories < 1:
        raise ValueError('traversal limits must be positive')

    root_logical = resolved_logical_path(root)
    root_physical = physical_path(root_logical)
    boundary = resolved_logical_path(containment_root or root_logical)
    normalized_skips = {_normal_name(name) for name in skip_dirs}
    if max_depth is not None and max_depth < 0:
        raise ValueError('maximum traversal depth cannot be negative')
    stack: list[tuple[Path, Path, int]] = [(root_physical, root_logical, 0)]
    visited_dirs: set[tuple[int, int] | str] = set()
    visited_files: set[tuple[int, int] | str] = set()
    files: list[TraversedFile] = []
    issues: list[TraversalIssue] = []
    directories_seen = 0
    files_seen = 0
    error: str | None = None

    while stack:
        current_physical, current_logical, current_depth = stack.pop()
        if not _is_within(current_physical, boundary):
            issues.append(TraversalIssue(
                rel_path=_rel_for_report(current_logical, root_logical),
                reason='resolves outside traversal boundary (symlink/junction)',
                affects_completeness=False,
            ))
            continue

        directory_identity = _identity(current_physical)
        if directory_identity in visited_dirs:
            continue
        visited_dirs.add(directory_identity)
        directories_seen += 1
        if directories_seen > limits.directories:
            error = 'TraversalDirectoryLimitExceeded'
            issues.append(TraversalIssue(
                rel_path=_rel_for_report(current_logical, root_logical),
                reason=(
                    f'directory safety limit exceeded ({limits.directories:,})'
                ),
                affects_completeness=True,
            ))
            break

        try:
            with os.scandir(current_physical) as iterator:
                entries = []
                for entry in iterator:
                    if len(entries) >= limits.files + limits.directories:
                        error = 'TraversalEntryLimitExceeded'
                        break
                    try:
                        entry.name.encode('utf-8')
                    except UnicodeError:
                        error = 'TraversalNameEncodingError'
                        break
                    entries.append(entry)
                if error in {'TraversalEntryLimitExceeded', 'TraversalNameEncodingError'}:
                    issues.append(TraversalIssue(
                        rel_path=_rel_for_report(current_logical, root_logical),
                        reason=error, affects_completeness=True,
                    ))
                    break
                entries.sort(key=lambda entry: (_normal_name(entry.name), entry.name))
        except OSError as exc:
            error = error or exception_text.type_name(exc)
            issues.append(TraversalIssue(
                rel_path=_rel_for_report(current_logical, root_logical),
                reason=f'unreadable: {exception_text.error_kind(exc)}',
                affects_completeness=True,
            ))
            continue

        child_directories: list[tuple[Path, Path, int]] = []
        for entry in entries:
            entry_physical = Path(entry.path)
            entry_logical = current_logical / entry.name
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
                    rel_path=_rel_for_report(entry_logical, root_logical),
                    reason=f'unreadable: {exception_text.error_kind(exc)}',
                    affects_completeness=True,
                ))
                continue

            if is_directory:
                relative_directory = entry_logical.relative_to(
                    root_logical
                ).as_posix()
                if _normal_name(entry.name) in normalized_skips:
                    issues.append(TraversalIssue(
                        rel_path=_rel_for_report(entry_logical, root_logical),
                        reason=f'matched skip-dir {entry.name!r}',
                        affects_completeness=False,
                    ))
                else:
                    descent_in_scope = (
                        recursive
                        and (max_depth is None or current_depth < max_depth)
                    )
                    policy_reason = (
                        directory_prune_reason(relative_directory)
                        if descent_in_scope
                        and directory_prune_reason is not None
                        else None
                    )
                    if policy_reason is not None:
                        issues.append(TraversalIssue(
                            rel_path=_rel_for_report(
                                entry_logical,
                                root_logical,
                            ),
                            reason=policy_reason,
                            affects_completeness=False,
                        ))
                    elif (
                        descent_in_scope
                        and (
                            should_descend is None
                            or should_descend(relative_directory)
                        )
                    ):
                        child_directories.append((
                            entry_physical,
                            entry_logical,
                            current_depth + 1,
                        ))
                continue
            if not is_file:
                continue

            files_seen += 1
            if files_seen > limits.files:
                error = 'TraversalFileLimitExceeded'
                issues.append(TraversalIssue(
                    rel_path=_rel_for_report(entry_logical, root_logical),
                    reason=f'file safety limit exceeded ({limits.files:,})',
                    affects_completeness=True,
                ))
                break

            relative_file = entry_logical.relative_to(root_logical).as_posix()
            if keep_file is not None and not keep_file(relative_file):
                continue
            file_identity = _resolved_path_identity(entry_physical)
            if file_identity in visited_files:
                continue
            visited_files.add(file_identity)
            files.append(TraversedFile(path=usable_path(entry_physical), rel_path=relative_file))

        # The stack is LIFO; reverse to visit the sorted first directory first.
        stack.extend(reversed(child_directories))
        if error == 'TraversalFileLimitExceeded':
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
