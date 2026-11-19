"""Physical file identity, durable replacement and bounded payload traversal."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import stat
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from daecore.filesystem_walk import physical_path
from daecore.private_files import control_directory

from ._types import WorkError


@dataclass
class _Budget:
    entries: int
    deadline: float
    bytes_removed: int = 0
    entries_removed: int = 0

    def spend(self) -> bool:
        if self.entries <= 0 or time.monotonic() >= self.deadline:
            return False
        self.entries -= 1
        return True


def sync_parent(path: Path) -> None:
    """Best-effort directory sync on platforms that permit directory handles.

    CPython cannot normally open a Windows directory this way, so the durable
    guarantee there is limited to the fsynced file plus atomic replacement.
    """
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    try:
        fd = os.open(path.parent, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _is_transient_replace_error(exc: OSError) -> bool:
    """Return whether a Windows file observer may have briefly blocked a replace or removal."""
    if os.name != 'nt':
        return False
    return (
        exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
        or getattr(exc, 'winerror', None) in {5, 32, 33}
    )


def remove_file(path: Path, *, timeout: float) -> None:
    """Remove a file, retrying Windows sharing errors until ``timeout`` has passed."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            path.unlink()
            return
        except OSError as exc:
            if time.monotonic() >= deadline or not _is_transient_replace_error(exc):
                raise
            time.sleep(0.05)


class PreimageChanged(OSError):
    """A file no longer holds the bytes a write to it was approved against.

    ``subject`` is ``'existence'`` when the file is gone and ``'content'``
    when its bytes differ.
    """

    def __init__(self, subject: Literal['existence', 'content']):
        super().__init__(f'target {subject} changed before it was written')
        self.subject = subject


def require_preimage(path: Path, sha256: str, *, on_bytes: Callable[[int, int], None] | None = None) -> None:
    """Raise :class:`PreimageChanged` unless ``path`` holds bytes with this SHA-256."""
    path = Path(path).absolute()
    try:
        with control_directory(path.parent) as parent:
            _require_preimage(path, sha256, parent, on_bytes=on_bytes)
    except FileNotFoundError:
        raise PreimageChanged('existence') from None


def _require_preimage(path: Path, sha256: str, parent: int | None, *,
                      on_bytes: Callable[[int, int], None] | None = None) -> None:
    """Compare the same parent entry that the following rename will replace."""
    from daecore.file_read import open_checked_regular

    try:
        with contextlib.ExitStack() as held:
            if os.name == 'nt':
                fd = held.enter_context(open_checked_regular(path))
            else:
                fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                held.callback(os.close, fd)
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise PreimageChanged('content')
            digest = hashlib.sha256()
            remaining = before.st_size
            if on_bytes is not None:
                on_bytes(0, before.st_size)
            while remaining:
                block = os.read(fd, min(remaining, 64 * 1024))
                if not block:
                    raise PreimageChanged('content')
                digest.update(block)
                remaining -= len(block)
                if on_bytes is not None:
                    on_bytes(before.st_size - remaining, before.st_size)
            current = os.stat(path if os.name == 'nt' else path.name, dir_fd=parent, follow_symlinks=False)
            if ((current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
                    != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                    or digest.hexdigest() != sha256):
                raise PreimageChanged('content')
    except FileNotFoundError:
        raise PreimageChanged('existence') from None


def replace_file(source: Path, destination: Path, *, replaces: str | None = None) -> None:
    """Replace a prepared file, with bounded retry of Windows sharing errors.

    ``replaces`` is the SHA-256 the destination must still hold; it is compared
    before every attempt, so neither staging nor a retry discards a concurrent
    save. No filesystem offers a compare-and-swap rename: the comparison narrows
    that window to the rename itself rather than closing it.
    """
    source, destination = Path(source).absolute(), Path(destination).absolute()
    with control_directory(source.parent, trusted=True) as source_parent, control_directory(destination.parent) as destination_parent:
        delays = (0.01, 0.02, 0.04, 0.08)
        for attempt in range(len(delays) + 1):
            if replaces is not None:
                _require_preimage(destination, replaces, destination_parent)
            try:
                if os.name == 'nt':
                    os.replace(source, destination)
                else:
                    os.replace(source.name, destination.name, src_dir_fd=source_parent, dst_dir_fd=destination_parent)
                return
            except OSError as exc:
                if attempt >= len(delays) or not _is_transient_replace_error(exc):
                    raise
                time.sleep(delays[attempt])


def _write_bytes(dest: Path, payload: bytes) -> bool:
    """The publication kernel; work metadata uses a sibling temporary directly."""
    fd: int | None = None
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=dest.parent,
            prefix=f'.{dest.name}.',
            suffix='.tmp',
        )
        tmp_path = Path(tmp_name)
        try:
            tmp_file = os.fdopen(fd, 'wb')
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None
            raise
        fd = None
        with tmp_file:
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        replace_file(tmp_path, dest)
        sync_parent(dest)
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False
    return True


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _directory_identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if _linked(info) or not stat.S_ISDIR(info.st_mode):
        raise WorkError(f"work directory was replaced or linked: {path}")
    return info.st_dev, info.st_ino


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


def _rmdir(path: Path, info: os.stat_result) -> None:
    """Remove an owned directory or junction without changing its target."""
    try:
        path.rmdir()
    except PermissionError:
        if os.name != 'nt' or not info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            raise
        _clear_readonly(path, info)
        path.rmdir()


def _remove_payload_leaf(current: Path, info, budget: _Budget) -> bool:
    """Remove a released file or link itself, preserving directory traversal ownership."""
    if _linked(info):
        # The released group owns the link, never its target. On
        # Windows a directory junction is removed with rmdir;
        # neither operation follows the target or changes its mode.
        if getattr(info, 'st_file_attributes', 0) & 0x10:
            _rmdir(current, info)
        else:
            current.unlink()
        budget.entries_removed += 1
        return True
    if not stat.S_ISDIR(info.st_mode):
        if not stat.S_ISREG(info.st_mode):
            raise WorkError(f"unsupported payload file type: {current}")
        try:
            current.unlink()
        except PermissionError:
            if os.name != 'nt' or info.st_mode & stat.S_IWRITE or info.st_nlink != 1:
                raise
            _clear_readonly(current, info)
            current.unlink()
        budget.bytes_removed += info.st_size
        budget.entries_removed += 1
        return True
    return False


def _remove_payload(path: Path, budget: _Budget) -> tuple[bool, int]:
    """Iterative postorder removal: no recursion or unbounded child lists."""
    before = budget.bytes_removed
    # Windows directory enumeration reaches its path limit before file lookup.
    # Carry extended spelling through the whole traversal, including short parents.
    stack = [(physical_path(path), None, None)]
    try:
        while stack:
            current, children, identity = stack[-1]
            if time.monotonic() >= budget.deadline:
                return False, budget.bytes_removed - before
            if children is None:
                if not budget.spend():
                    return False, budget.bytes_removed - before
                try:
                    info = current.lstat()
                except FileNotFoundError:
                    stack.pop()
                    continue
                if _remove_payload_leaf(current, info, budget):
                    stack.pop()
                    continue
                stack[-1] = (current, os.scandir(current), (info.st_dev, info.st_ino))
                continue
            if _directory_identity(current) != identity:
                raise WorkError(f"payload directory changed during removal: {current}")
            try:
                child = next(children)
            except StopIteration:
                children.close()
                _rmdir(current, current.lstat())
                budget.entries_removed += 1
                stack.pop()
            else:
                stack.append((current / child.name, None, None))
        return True, budget.bytes_removed - before
    finally:
        for _path, children, _identity in stack:
            if children is not None:
                children.close()


def _regular_identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise WorkError('publication file was replaced or linked')
    return info.st_dev, info.st_ino
