"""Copy recovery trees into private storage without traversing destination aliases."""
from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from daecore.file_read import open_checked_regular
from daecore.file_replace import LONG_WAIT_S, while_busy
from daecore.private_files import control_directory, create_private_directory, open_private

_BLOCK_BYTES = 64 * 1024

type _Record = Callable[[str, str, int | None, str | None, str | None], None]


@dataclass(frozen=True, slots=True)
class CopiedPathChange:
    """One owner's replacement inside a verified, unpublished tree copy.

    No contents and no link means removal. The relocation coordinator binds
    and publishes changes; producers only describe their own metadata.
    """

    relative_path: str
    contents: bytes | None = None
    symlink_target: str | None = None

    def __post_init__(self) -> None:
        if not _is_normal_relative(self.relative_path):
            raise ValueError('copied path change must name one normalized relative path')
        if self.contents is not None and not isinstance(self.contents, bytes):
            raise TypeError('copied file contents must be bytes')
        if self.symlink_target is not None and (self.contents is not None or not _is_link_target(self.symlink_target)):
            raise ValueError('copied symlink change is invalid')


def _is_normal_relative(name: str) -> bool:
    path = Path(name)
    if path.is_absolute() or path.drive or '..' in path.parts:
        return False
    return path.as_posix() == name != '.'


def _is_link_target(value: object) -> bool:
    return isinstance(value, str) and bool(value) and '\x00' not in value


@dataclass(frozen=True, slots=True)
class _Entry:
    """A name in a held folder. Windows holds the folder itself, so there it has no descriptor and the path is used."""

    path: Path
    folder: int | None

    @property
    def name(self) -> Path | str:
        """What to pass beside ``dir_fd=folder``."""
        return self.path if self.folder is None else self.path.name


@contextlib.contextmanager
def _held(entry: _Entry, *, directory: bool) -> Iterator[int | None]:
    if entry.folder is None:
        with (control_directory(entry.path) if directory else open_checked_regular(entry.path)) as held:
            yield held
        return
    kind = os.O_DIRECTORY if directory else os.O_NONBLOCK
    held = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW | kind, dir_fd=entry.folder)
    try:
        yield held
    finally:
        os.close(held)


def _create_file(target: _Entry, *, share_delete: bool) -> int:
    if target.folder is None:
        return open_private(target.path, share_delete=share_delete)
    return os.open(target.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=target.folder)


def _copy_bytes(source: int, stream, size: int, digest) -> bool:
    """Copy ``size`` bytes. False when the source ends before them."""
    remaining = size
    while remaining:
        block = os.read(source, min(remaining, _BLOCK_BYTES))
        if not block:
            return False
        stream.write(block)
        if digest is not None:
            digest.update(block)
        remaining -= len(block)
    return True


def _copy_file(source: _Entry, target: _Entry, *, digest=None, preserve_mtime: bool = False) -> int:
    """Copy one regular file and return its size; ``digest`` is fed every block as it is read."""
    with _held(source, directory=False) as reading:
        before = os.fstat(reading)
        if not stat.S_ISREG(before.st_mode):
            raise OSError(f'recovery source is not a regular file: {source.path}')
        with os.fdopen(_create_file(target, share_delete=not preserve_mtime), 'wb') as stream:
            if not _copy_bytes(reading, stream, before.st_size, digest):
                raise _changed(source)
            stream.flush()
            if preserve_mtime:
                # Windows sets times by name. Hold this file against replacement until then.
                os.utime(target.path if os.name == 'nt' else stream.fileno(), ns=(before.st_atime_ns, before.st_mtime_ns))
            if os.name != 'nt':
                # Keep copied runtimes runnable without restoring broad or
                # privileged permissions from the source.
                os.fchmod(stream.fileno(), 0o600 | (before.st_mode & stat.S_IXUSR))
            os.fsync(stream.fileno())
        after = os.fstat(reading)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise _changed(source)
        return before.st_size


def _changed(source: _Entry) -> OSError:
    return OSError(f'recovery source changed during copy: {source.path}')


class _TreeCopy:
    """One pass over a source tree. ``record`` is told each entry once it is copied."""

    def __init__(self, root: Path, *, excluded: frozenset[str], preserve_mtime: Callable[[str], bool] | None,
                 record: _Record | None) -> None:
        self._root = root
        self._excluded = excluded
        self._preserve_mtime = preserve_mtime or (lambda _relative: False)
        self._hashes = record is not None  # Nobody else needs the digests.
        self._record = record or (lambda *_entry: None)

    def copy_children(self, source: Path, target: Path, source_fd: int | None, target_fd: int | None) -> None:
        """Copy what is in one held folder into another one."""
        with os.scandir(source if source_fd is None else source_fd) as children:
            for child in children:
                relative = (source / child.name).relative_to(self._root).as_posix()
                if relative not in self._excluded:
                    self._copy(relative, child.stat(follow_symlinks=False),
                               _Entry(source / child.name, source_fd), _Entry(target / child.name, target_fd))

    def _copy(self, relative: str, info: os.stat_result, source: _Entry, target: _Entry) -> None:
        if stat.S_ISLNK(info.st_mode):
            self._copy_link(relative, info, source, target)
        elif getattr(info, 'st_file_attributes', 0) & 0x400:
            raise OSError(f'recovery tree contains a directory alias: {source.path}')
        elif stat.S_ISDIR(info.st_mode):
            self._copy_folder(relative, source, target)
        elif stat.S_ISREG(info.st_mode):
            digest = hashlib.sha256() if self._hashes else None
            size = _copy_file(source, target, digest=digest, preserve_mtime=self._preserve_mtime(relative))
            self._record(relative, 'file', size, digest.hexdigest() if digest else None, None)
        else:
            raise OSError(f'recovery tree contains an unsupported file: {source.path}')

    def _copy_link(self, relative: str, info: os.stat_result, source: _Entry, target: _Entry) -> None:
        link = os.readlink(source.name, dir_fd=source.folder)
        os.symlink(link, target.name, dir_fd=target.folder,
                   target_is_directory=bool(getattr(info, 'st_file_attributes', 0) & 0x10))
        self._record(relative, 'symlink', None, None, link)

    def _copy_folder(self, relative: str, source: _Entry, target: _Entry) -> None:
        if target.folder is None:
            create_private_directory(target.path)
        else:
            os.mkdir(target.name, 0o700, dir_fd=target.folder)
        self._record(relative, 'directory', None, None, None)
        with _held(source, directory=True) as source_fd, _held(target, directory=True) as target_fd:
            self.copy_children(source.path, target.path, source_fd, target_fd)


def copy_private_tree(source: Path, target: Path, *, excluded: frozenset[str] = frozenset(),
                      preserve_mtime: Callable[[str], bool] | None = None, record: _Record | None = None) -> None:
    """Populate an existing private root; every payload entry must be new.

    Exclusions name exact source-relative paths, including root metadata.
    Symlinks are copied as links; directory reparse points are refused. POSIX
    operations use held directory descriptors, Windows holds each physical
    parent against rename. A partial copy remains private for owner recovery.

    ``record`` is told each entry as it is copied: its relative path, its kind (``file``,
    ``directory`` or ``symlink``), and for a file its size and the SHA-256 of the bytes that
    were read, or for a link its target. A caller that needs a description of what was copied
    gets it from this one read of the source.
    """
    source, target = Path(source), Path(target)
    excluded = frozenset(CopiedPathChange(value).relative_path for value in excluded)
    tree = _TreeCopy(source, excluded=excluded, preserve_mtime=preserve_mtime, record=record)
    with control_directory(source) as source_fd, control_directory(target, private=True) as target_fd:
        tree.copy_children(source, target, source_fd, target_fd)


def remove_control_file(path: Path) -> None:
    """Remove one selected recovery file under its held parent; an absent file is already gone."""
    with contextlib.suppress(FileNotFoundError), control_directory(path.parent, trusted=True) as parent:
        while_busy(partial(os.unlink, path if parent is None else path.name, dir_fd=parent), seconds=LONG_WAIT_S)


def remove_control_tree(path: Path) -> None:
    """Remove a selected recovery tree under held parents, never following links."""
    with control_directory(path.parent, trusted=True) as parent:
        if parent is None:
            _remove_held_tree(path)
        else:
            shutil.rmtree(path.name, dir_fd=parent)


def _remove_held_tree(folder: Path) -> None:
    """Windows cannot remove below a descriptor, so hold each folder by its path while its children go."""
    with control_directory(folder), os.scandir(folder) as children:
        for child in children:
            path, info = folder / child.name, child.stat(follow_symlinks=False)
            linked = bool(info.st_file_attributes & 0x400)
            if stat.S_ISDIR(info.st_mode) and not linked:
                _remove_held_tree(path)
            else:
                # A directory link goes with rmdir, which leaves its target alone.
                remove = path.rmdir if linked and info.st_file_attributes & 0x10 else path.unlink
                while_busy(remove, seconds=LONG_WAIT_S)
    while_busy(folder.rmdir, seconds=LONG_WAIT_S)
