"""Filesystem observations that never turn an access failure into absence.

Only a missing path is absent. Other OS errors propagate to the caller, which
owns the operation's refusal or degraded result. These observations are not a
lock: callers still validate identity when opening or publishing a file.
"""
from __future__ import annotations

import fnmatch
import os
import stat
from collections.abc import Iterator
from pathlib import Path


def path_stat(path: str | os.PathLike, *, follow_symlinks: bool = True) -> os.stat_result | None:
    """Inspect a path, returning None only when the OS confirms it is missing."""
    try:
        return Path(path).stat(follow_symlinks=follow_symlinks)
    except FileNotFoundError:
        return None


def path_exists(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test presence; non-following probes count a dangling link as present."""
    return path_stat(path, follow_symlinks=follow_symlinks) is not None


def path_is_file(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test regular-file type without suppressing inspection errors."""
    info = path_stat(path, follow_symlinks=follow_symlinks)
    return info is not None and stat.S_ISREG(info.st_mode)


def path_is_dir(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test directory type without suppressing inspection errors."""
    info = path_stat(path, follow_symlinks=follow_symlinks)
    return info is not None and stat.S_ISDIR(info.st_mode)


def path_is_symlink(path: str | os.PathLike) -> bool:
    """Inspect the directory entry itself; an unreadable link is not a plain file."""
    info = path_stat(path, follow_symlinks=False)
    return info is not None and stat.S_ISLNK(info.st_mode)


def path_is_junction(path: str | os.PathLike) -> bool:
    """Inspect a Windows mount-point reparse tag without following its target."""
    if os.name != 'nt':
        return False
    info = path_stat(path, follow_symlinks=False)
    return info is not None and getattr(info, 'st_reparse_tag', None) == stat.IO_REPARSE_TAG_MOUNT_POINT


def _probe_children(directory: Path) -> list[Path]:
    # Exhaust before returning: an iterator failure must not certify an empty
    # or partial directory. An observed directory disappearing is a failed scan.
    with os.scandir(directory) as entries:
        return [directory / entry.name for entry in entries]


def path_glob(root: str | os.PathLike, pattern: str) -> Iterator[Path]:
    """Match relative path segments, surfacing every attempted scan's errors.

    Like Path.glob, wildcards include dotfiles and use the platform's case
    rules. Explicit segments may follow directory links; ** does not descend
    through symlinks (Windows junctions retain Path.glob's directory behavior).
    A missing root yields no matches. No domain pruning or
    filesystem mutation belongs here.
    """
    base = Path(root)
    parsed = Path(pattern)
    if not pattern or parsed.is_absolute() or parsed.drive or '..' in parsed.parts:
        raise ValueError('filesystem pattern must be a nonempty relative path without ..')
    parts = parsed.parts
    if any('**' in part and part != '**' for part in parts):
        raise ValueError('** must be an entire path segment')
    directory_only = pattern.endswith(('/', os.sep))
    if not path_is_dir(base):
        return

    def match(directory: Path, remaining: tuple[str, ...]) -> Iterator[Path]:
        if not remaining:
            yield directory
            return
        part, *tail = remaining
        rest = tuple(tail)
        if part == '**':
            yield from match(directory, rest)
            for child in _probe_children(directory):
                info = path_stat(child, follow_symlinks=False)
                if info is not None and stat.S_ISDIR(info.st_mode):
                    yield from match(child, remaining)
            return
        wildcard = any(character in part for character in '*?[')
        candidates = _probe_children(directory) if wildcard else [directory / part]
        for child in candidates:
            if wildcard and not fnmatch.fnmatch(child.name, part):
                continue
            if rest or directory_only:
                if path_is_dir(child):
                    yield from match(child, rest)
            elif wildcard or path_exists(child, follow_symlinks=False):
                yield child

    yield from match(base, parts)


def path_rglob(root: str | os.PathLike, pattern: str) -> Iterator[Path]:
    """Recursively match using the same strict scan and directory-link policy."""
    yield from path_glob(root, '**/' + pattern)


def path_walk(root: str | os.PathLike, *, topdown: bool = True) -> Iterator[tuple[str, list[str], list[str]]]:
    """The prunable os.walk interface, with incomplete scans always reported.

    Callers retain their directory pruning and ordering. Missing roots also
    raise: an owner that admits initial absence must establish it explicitly.
    """
    pending: list[tuple[Path, list[str] | None, list[str] | None]] = [(Path(root), None, None)]
    while pending:
        directory, directories, files = pending.pop()
        if directories is not None:
            yield str(directory), directories, files or []
            continue
        directories, files = [], []
        for child in _probe_children(directory):
            (directories if path_is_dir(child) else files).append(child.name)
        if topdown:
            # The caller may prune or reorder this exact list before descent.
            yield str(directory), directories, files
        else:
            pending.append((directory, directories, files))
        for name in reversed(directories):
            child = directory / name
            # Recheck after the caller yields control, as os.walk does, without
            # its suppressed islink errors. Junctions retain platform behavior.
            if not path_is_symlink(child):
                pending.append((child, None, None))
