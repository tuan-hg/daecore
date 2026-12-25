"""Remove released work within a budget of entries and time, and only ever the entries themselves."""
from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore._exclusive_lock import LockHeldError
from daecore.file_replace import FILE_WAIT_S, remove_file, while_busy
from daecore.filesystem_walk import physical_path

from ._identity import directory_identity, linked
from .results import WorkError, WorkResult

_GROUP_ENTRIES = 4096
_GROUP_SECONDS = 2.0


@dataclass
class Budget:
    """What one pass may still remove, and what it removed."""

    entries: int
    deadline: float
    bytes_removed: int = 0
    entries_removed: int = 0

    @classmethod
    def for_group(cls, seconds: float = _GROUP_SECONDS) -> Budget:
        return cls(_GROUP_ENTRIES, time.monotonic() + max(0.0, seconds))

    def expired(self) -> bool:
        return time.monotonic() >= self.deadline

    def spend(self) -> bool:
        if self.entries <= 0 or self.expired():
            return False
        self.entries -= 1
        return True

    def outcomes(self, path: Path) -> Callable[[str, str], WorkResult]:
        """Results for ``path`` that count what is removed from now on."""
        size, entries = self.bytes_removed, self.entries_removed

        def outcome(status: str, reason: str) -> WorkResult:
            return WorkResult(path, status, reason, self.bytes_removed - size,
                              entries_removed=self.entries_removed - entries)

        return outcome


def outcome_of(path: Path, removal: Callable[[], WorkResult]) -> WorkResult:
    """The result of ``removal``, its refusals included."""
    try:
        return removal()
    except FileNotFoundError:
        return WorkResult(path, 'absent', 'already removed')
    except LockHeldError:
        return WorkResult(path, 'deferred', 'an owner or reader holds the lease')
    except (OSError, WorkError) as exc:
        return WorkResult(path, 'failed', str(exc))


def _clear_readonly(path: Path, info: os.stat_result) -> None:
    """Change the owned entry's attributes, never a symlink or junction target."""
    current = path.lstat()
    if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
        raise WorkError('entry changed before readonly-attribute recovery')
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    set_attributes = kernel.SetFileAttributesW
    set_attributes.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    set_attributes.restype = wintypes.BOOL
    if not set_attributes(str(path), current.st_file_attributes & ~stat.FILE_ATTRIBUTE_READONLY):
        raise ctypes.WinError(ctypes.get_last_error())


def _moment(deadline: float) -> float:
    """How long to wait for a program that has an entry open: never past the pass that removes it."""
    return min(FILE_WAIT_S, max(0.0, deadline - time.monotonic()))


def unlink(path: Path, *, deadline: float) -> None:
    """Remove one of the group's own small files."""
    remove_file(path, timeout=_moment(deadline))


def _despite_readonly(remove: Callable[[], None], path: Path, info: os.stat_result, *, readonly: bool, deadline: float) -> None:
    """Windows refuses to remove a read-only entry. Clear that attribute, on this same entry only."""
    def attempt() -> None:
        try:
            remove()
        except PermissionError:
            if os.name != 'nt' or not readonly:
                raise
            _clear_readonly(path, info)
            remove()

    while_busy(attempt, seconds=_moment(deadline))


def remove_directory(path: Path, info: os.stat_result, *, deadline: float) -> None:
    """Remove an owned folder or junction without changing its target."""
    readonly = bool(getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_READONLY)
    _despite_readonly(path.rmdir, path, info, readonly=readonly, deadline=deadline)


def _remove_leaf(path: Path, info: os.stat_result, budget: Budget) -> None:
    """Remove a file or a link itself. The released group owns the link, never its target."""
    if linked(info):
        # Windows removes a directory junction with rmdir, which follows nothing and changes no mode.
        if getattr(info, 'st_file_attributes', 0) & 0x10:
            remove_directory(path, info, deadline=budget.deadline)
        else:
            unlink(path, deadline=budget.deadline)
    elif stat.S_ISREG(info.st_mode):
        single = info.st_nlink == 1  # Another name of the same file would lose the attribute too.
        _despite_readonly(path.unlink, path, info, readonly=single and not info.st_mode & stat.S_IWRITE, deadline=budget.deadline)
        budget.bytes_removed += info.st_size
    else:
        raise WorkError(f'unsupported payload file type: {path}')
    budget.entries_removed += 1


class _OpenFolder:
    """A payload folder whose children are being removed."""

    def __init__(self, path: Path, info: os.stat_result) -> None:
        self.path = path
        self.identity = info.st_dev, info.st_ino
        self.children = os.scandir(path)

    def next_child(self) -> Path | None:
        if directory_identity(self.path) != self.identity:
            raise WorkError(f'payload directory changed during removal: {self.path}')
        child = next(self.children, None)
        return None if child is None else self.path / child.name

    def close(self) -> None:
        self.children.close()


def _enter(path: Path, budget: Budget) -> _OpenFolder | None:
    """Remove a leaf, or open a folder to remove its children first. An entry that is gone needs neither."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if linked(info) or not stat.S_ISDIR(info.st_mode):
        _remove_leaf(path, info, budget)
        return None
    return _OpenFolder(path, info)


def remove_payload(path: Path, budget: Budget) -> bool:
    """Remove everything at ``path``, children first. False when the budget ended before that.

    It neither recurses nor lists a whole folder, so depth and size cost no memory.
    """
    # Windows directory enumeration reaches its path limit before file lookup.
    # Carry extended spelling through the whole traversal, including short parents.
    entry: Path | None = physical_path(path)
    opened: list[_OpenFolder] = []
    try:
        while entry is not None or opened:
            if entry is None:
                if budget.expired():
                    return False
                entry = _next_entry(opened, budget)
                continue
            if not budget.spend():
                return False
            folder, entry = _enter(entry, budget), None
            if folder is not None:
                opened.append(folder)
        return True
    finally:
        for folder in opened:
            folder.close()


def _next_entry(opened: list[_OpenFolder], budget: Budget) -> Path | None:
    """The next child of the innermost folder. A folder without one left is removed itself."""
    folder = opened[-1]
    child = folder.next_child()
    if child is None:
        folder.close()
        remove_directory(folder.path, folder.path.lstat(), deadline=budget.deadline)
        budget.entries_removed += 1
        opened.pop()
    return child
