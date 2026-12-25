"""Stage a private file under a lease, then put it in place whole: over a file, under a new name, or not at all."""
from __future__ import annotations

import contextlib
import errno
import os
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from itertools import islice
from pathlib import Path
from typing import IO

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.file_read import FileChangedError
from daecore.file_replace import (
    FILE_WAIT_S,
    PreimageChanged,
    remove_file,
    replace_file,
    require_preimage,
    sync_parent,
    while_busy,
)
from daecore.private_files import control_directory, open_private

from ._folders import LONGEST_WAIT_S, WorkFolder
from ._identity import directory_identity, file_identity
from ._layout import WITHDRAWN
from .results import WorkError
from .work_area import WorkArea

_WHAT = 'publication file'


class PublicationUnsupportedError(OSError):
    """The filesystem refused to publish a new name without overwriting."""


class StagedFile:
    """A leased private file. Cleanup leaves it alone until it is published or dropped."""

    def __init__(self, area: WorkArea, path: Path, handle: IO, lease: contextlib.ExitStack) -> None:
        self.path = path
        self.handle = handle
        self.attempted = False
        self._area = area
        self._lease = lease
        self._published: tuple[Path, os.stat_result] | None = None
        info = os.fstat(handle.fileno())
        self._identity = info.st_dev, info.st_ino

    def write(self, payload: bytes) -> None:
        self.handle.write(payload)
        self.flush()

    def flush(self) -> None:
        """Put everything written so far on disk."""
        self.handle.flush()
        os.fsync(self.handle.fileno())

    @contextlib.contextmanager
    def publication(self, *, timeout: float = LONGEST_WAIT_S) -> Iterator[Path]:
        """Give the lease up for the final move, which the publication lock protects from cleanup instead."""
        folder = self._area.folder
        with folder.publishing(deadline=time.monotonic() + max(0.0, timeout)):
            if file_identity(self.path, _WHAT) != self._identity:
                raise WorkError('publication file identity changed')
            self._lease.close()
            self.attempted = True
            try:
                yield self.path
            finally:
                with contextlib.suppress(OSError, WorkError, LockHeldError):
                    if not file_probe.path_exists(self.path):
                        # Successful publication is already acknowledged. A
                        # busy local registry only defers empty-root cleanup.
                        folder.retire(deadline=time.monotonic())

    def replace(self, destination: Path, *, replaces: str | None = None, seconds: float = FILE_WAIT_S) -> None:
        """Publish over ``destination``, or fail and leave it as it was. The options are those of ``replace_file``."""
        self.flush()
        with self.publication() as path, _dropped_after(path):
            replace_file(path, destination, replaces=replaces, seconds=seconds)
            sync_parent(destination)

    def publish_new(self, destinations: Iterable[Path]) -> Path | None:
        """Publish under the first free name, or None when all are taken. No file is ever overwritten."""
        self.flush()
        with self.publication() as path, _dropped_after(path), control_directory(path.parent, trusted=True) as parent:
            for candidate in destinations:
                destination = Path(candidate).absolute()
                published = _give_new_name(path, destination, parent)
                if published is not None:
                    self._published = destination, published
                    return destination
            return None

    def withdraw_published(self, *, sha256: str) -> bool:
        """Report whether cleanup removed the exact file we published."""
        return withdraw_if_unchanged(self._area.home, *self._published, sha256=sha256)

    def discard(self, *, timeout: float = LONGEST_WAIT_S) -> None:
        """Wait for removal when deferred cleanup would leave sensitive bytes behind."""
        started = time.monotonic()
        with self.publication(timeout=timeout) as path:
            remove_file(path, timeout=max(0.0, timeout - (time.monotonic() - started)))


@contextlib.contextmanager
def _dropped_after(path: Path) -> Iterator[None]:
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _give_new_name(path: Path, destination: Path, source_parent: int | None) -> os.stat_result | None:
    """Publish ``path`` as ``destination`` and describe what is there now; None when the name is taken."""
    with control_directory(destination.parent) as parent:
        try:
            if os.name == 'nt':
                while_busy(partial(os.rename, path, destination))
            else:
                os.link(path.name, destination.name, src_dir_fd=source_parent, dst_dir_fd=parent, follow_symlinks=False)
        except FileExistsError:
            return None
        except OSError as exc:
            if _cannot_give_new_names(exc):
                raise PublicationUnsupportedError(
                    exc.errno, 'the filesystem refused publication without overwriting') from exc
            raise
        # FAT can assign a different file index at the published name.
        published = destination.lstat()
        sync_parent(destination)
        return published


def _cannot_give_new_names(exc: OSError) -> bool:
    # POSIX filesystems without hard links can also return EPERM.
    return exc.errno in {errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS} or os.name != 'nt' and exc.errno == errno.EPERM


@contextlib.contextmanager
def staged_file(area: WorkArea, *, mode: int = 0o600, readers=()) -> Iterator[StagedFile]:
    """Stage one private file in ``area``. It goes at the end unless it was published."""
    path = area.root / f'atomic-file-{uuid.uuid4().hex}.tmp'
    with contextlib.ExitStack() as lease:
        created = staged = None
        try:
            with area.folder.publishing(create=True):
                descriptor = open_private(path, mode=mode, readers=readers, read_write=True)
                created = _prepared(descriptor, mode)
                handle = lease.enter_context(acquire_lease(path, exclusive=True, create=False, descriptor=descriptor))
            staged = StagedFile(area, path, handle, lease)
            yield staged
        finally:
            if staged is None or not staged.attempted:
                _drop(area.folder, path, created, lease)


def _prepared(descriptor: int, mode: int) -> tuple[int, int]:
    """Give a new file its exact mode and return its identity. A failure closes it."""
    try:
        if os.name != 'nt':
            # Publication mode is explicit, including preserved
            # executable/group bits; process umask must not alter it.
            os.fchmod(descriptor, mode)
        info = os.fstat(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    return info.st_dev, info.st_ino


def _drop(folder: WorkFolder, path: Path, created: tuple[int, int] | None, lease: contextlib.ExitStack) -> None:
    """Remove a file that was never published. Scheduled cleanup removes the one this cannot."""
    deadline = time.monotonic()
    with contextlib.suppress(OSError, WorkError, LockHeldError), folder.publishing(deadline=deadline):
        lease.close()
        if created is not None and file_identity(path, _WHAT) == created:
            path.unlink()
        folder.retire(deadline=deadline)


def publish_bytes(area: WorkArea, destination: Path, payload: bytes, *, overwrite: bool = True, mode: int = 0o600,
                  replaces: str | None = None, readers=()) -> bool:
    """Publish one file, checking the prior digest when supplied. False means that a new name was taken."""
    if replaces is not None and not overwrite:
        raise ValueError('a publication that must not overwrite cannot replace an expected file')
    destination = Path(destination).absolute()
    with staged_file(area, mode=mode, readers=readers) as staged:
        staged.handle.write(payload)
        if not overwrite:
            return staged.publish_new((destination,)) is not None
        staged.replace(destination, replaces=replaces)
        return True


def _same_content(one: os.stat_result, other: os.stat_result) -> bool:
    return (one.st_size, one.st_mtime_ns) == (other.st_size, other.st_mtime_ns)


def withdraw_if_unchanged(home: Path, destination: Path, original: os.stat_result, *, sha256: str,
                          on_bytes: Callable[[int, int], None] | None = None) -> bool:
    """Remove the file that ``original`` describes, only while its bytes still match. False leaves it in place."""
    area = WorkArea.for_publication(home, destination, in_destination=True)
    with control_directory(destination.parent) as parent:
        name = destination if os.name == 'nt' else destination.name
        try:
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not os.path.samestat(original, current) or not _same_content(original, current):
            return False
        # Move into our guarded directory before unlinking. A last-moment
        # replacement must survive the interval between inspection and rename.
        with area.folder.publishing(create=True):
            restore_withdrawal(area.root)
            held = area.root / WITHDRAWN / destination.name
            held.parent.mkdir(mode=0o700)
            sync_parent(held.parent)
            try:
                try:
                    while_busy(partial(os.rename, name, held, src_dir_fd=parent))
                except FileNotFoundError:
                    return False
                sync_parent(held)
                sync_parent(destination)
                return _remove_if_unchanged(held, original, sha256, on_bytes)
            finally:
                restore_withdrawal(area.root)
                with contextlib.suppress(OSError, WorkError, LockHeldError):
                    area.folder.retire(deadline=time.monotonic())


def _remove_if_unchanged(held: Path, original: os.stat_result, sha256: str,
                         on_bytes: Callable[[int, int], None] | None) -> bool:
    if not _same_content(original, held.lstat()):
        return False
    try:
        require_preimage(held, sha256, on_bytes=on_bytes)
    except (PreimageChanged, FileChangedError):
        return False
    remove_file(held)
    return True


def restore_withdrawal(folder: Path) -> None:
    """Under the publication lock, return an interrupted withdrawal to its original name beside ``folder``."""
    holding = folder / WITHDRAWN
    try:
        directory_identity(holding)
    except FileNotFoundError:
        return
    with os.scandir(holding) as children:
        names = [child.name for child in islice(children, 2)]
    if len(names) > 1:
        raise WorkError(f'unexpected files in the withdrawal directory: {holding}')
    for name in names:
        _restore(holding / name, folder.parent / name)
    holding.rmdir()
    sync_parent(holding)


def _restore(held: Path, destination: Path) -> None:
    try:
        with control_directory(destination.parent) as parent:
            if os.name == 'nt':
                while_busy(partial(os.rename, held, destination))
            else:
                _link_back(held, destination.name, parent)
                held.unlink()
        sync_parent(destination)
    except OSError as exc:
        raise WorkError(f'the export file was preserved at {held}') from exc


def _link_back(held: Path, name: str, parent: int) -> None:
    try:
        os.link(held, name, dst_dir_fd=parent, follow_symlinks=False)
    except FileExistsError:
        # A previous restore may have linked the file and then stopped.
        current = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if not os.path.samestat(current, held.lstat()):
            raise


__all__ = ['PublicationUnsupportedError', 'StagedFile', 'publish_bytes', 'staged_file', 'withdraw_if_unchanged']
