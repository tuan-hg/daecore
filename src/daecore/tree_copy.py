"""Copy recovery trees into private storage without traversing destination aliases."""
from __future__ import annotations

import os
import shutil
import stat
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from daecore.file_read import open_checked_regular
from daecore.private_files import control_directory, create_private_directory, open_private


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
        path = Path(self.relative_path)
        if (not self.relative_path or path.is_absolute() or path.drive
                or path.as_posix() != self.relative_path or '..' in path.parts
                or self.relative_path in {'.', '..'}):
            raise ValueError('copied path change must name one normalized relative path')
        if self.contents is not None and not isinstance(self.contents, bytes):
            raise TypeError('copied file contents must be bytes')
        if self.symlink_target is not None and (
            self.contents is not None or not isinstance(self.symlink_target, str)
            or not self.symlink_target or '\x00' in self.symlink_target
        ):
            raise ValueError('copied symlink change is invalid')


@contextmanager
def _child_directory(path: Path, parent: int | None):
    if parent is None:
        with control_directory(path) as directory:
            yield directory
    else:
        directory = os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        try:
            yield directory
        finally:
            os.close(directory)


@contextmanager
def _input(path: Path, parent: int | None):
    if parent is None:
        with open_checked_regular(path) as fd:
            yield fd
    else:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            yield fd
        finally:
            os.close(fd)


def _copy_file(source: Path, target: Path, source_parent: int | None, target_parent: int | None) -> None:
    with _input(source, source_parent) as input_fd:
        before = os.fstat(input_fd)
        if not stat.S_ISREG(before.st_mode):
            raise OSError(f'recovery source is not a regular file: {source}')
        output = (open_private(target) if target_parent is None else
                  os.open(target.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=target_parent))
        with os.fdopen(output, 'wb') as stream:
            remaining = before.st_size
            while remaining:
                block = os.read(input_fd, min(remaining, 64 * 1024))
                if not block:
                    raise OSError(f'recovery source changed during copy: {source}')
                stream.write(block)
                remaining -= len(block)
            stream.flush()
            if os.name != 'nt':
                # Keep copied runtimes runnable without restoring broad or
                # privileged permissions from the source.
                os.fchmod(stream.fileno(), 0o600 | (before.st_mode & stat.S_IXUSR))
            os.fsync(stream.fileno())
        after = os.fstat(input_fd)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError(f'recovery source changed during copy: {source}')


def copy_private_file(source: Path, target: Path) -> None:
    """Copy a missing recovery file, refusing an occupied destination of any kind.

    Bytes land in a private, uniquely named sibling and are published without
    replacement, so an interrupted copy never leaves a partial file under the
    final name for a later recovery attempt to reject as divergent. No existing
    entry is removed, since any name, a staging name included, may be restored
    payload; a copy killed outright leaves its private partial sibling behind.
    """
    staged = target.with_name(f'.{target.name}.{os.urandom(8).hex()}.recovering')
    with control_directory(source.parent) as source_parent, control_directory(target.parent, trusted=True) as target_parent:
        def name(path: Path):
            return path if target_parent is None else path.name

        try:
            os.lstat(name(target), dir_fd=target_parent)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(str(target))
        try:
            _copy_file(source, staged, source_parent, target_parent)
            if target_parent is None:
                os.rename(staged, target)  # Windows rename never replaces.
            else:
                os.link(staged.name, target.name, src_dir_fd=target_parent, dst_dir_fd=target_parent,
                        follow_symlinks=False)
                os.unlink(staged.name, dir_fd=target_parent)
        except BaseException:
            with suppress(OSError):
                os.unlink(name(staged), dir_fd=target_parent)
            raise


def copy_private_tree(source: Path, target: Path, *, excluded: frozenset[str] = frozenset()) -> None:
    """Populate an existing private root; every payload entry must be new.

    Exclusions name exact source-relative paths, including root metadata.
    Symlinks are copied as links; directory reparse points are refused. POSIX
    operations use held directory descriptors, Windows holds each physical
    parent against rename. A partial copy remains private for owner recovery.
    """
    source, target = Path(source), Path(target)
    excluded = frozenset(CopiedPathChange(value).relative_path for value in excluded)

    def walk(src: Path, dst: Path, src_fd: int | None, dst_fd: int | None) -> None:
        with os.scandir(src_fd if src_fd is not None else src) as entries:
            for entry in entries:
                source_path, target_path = src / entry.name, dst / entry.name
                if source_path.relative_to(source).as_posix() in excluded:
                    continue
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    link = os.readlink(source_path if src_fd is None else entry.name, dir_fd=src_fd)
                    os.symlink(link, target_path if dst_fd is None else entry.name, dir_fd=dst_fd,
                               target_is_directory=bool(getattr(info, 'st_file_attributes', 0) & 0x10))
                elif getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise OSError(f'recovery tree contains a directory alias: {source_path}')
                elif stat.S_ISDIR(info.st_mode):
                    if dst_fd is None:
                        create_private_directory(target_path)
                    else:
                        os.mkdir(entry.name, 0o700, dir_fd=dst_fd)
                    with _child_directory(source_path, src_fd) as child_src, _child_directory(target_path, dst_fd) as child_dst:
                        walk(source_path, target_path, child_src, child_dst)
                elif stat.S_ISREG(info.st_mode):
                    _copy_file(source_path, target_path, src_fd, dst_fd)
                else:
                    raise OSError(f'recovery tree contains an unsupported file: {source_path}')

    with control_directory(source) as source_fd, control_directory(target, private=True) as target_fd:
        walk(source, target, source_fd, target_fd)


def remove_control_tree(path: Path) -> None:
    """Remove a selected recovery tree under held parents, never following links."""
    with control_directory(path.parent, trusted=True) as parent:
        if parent is not None:
            shutil.rmtree(path.name, dir_fd=parent)
            return

        def remove(directory: Path) -> None:
            with control_directory(directory):
                with os.scandir(directory) as entries:
                    for entry in entries:
                        child = directory / entry.name
                        info = entry.stat(follow_symlinks=False)
                        if getattr(info, 'st_file_attributes', 0) & 0x400:
                            if info.st_file_attributes & 0x10:
                                child.rmdir()
                            else:
                                child.unlink()
                        elif stat.S_ISDIR(info.st_mode):
                            remove(child)
                        else:
                            child.unlink()
            directory.rmdir()

        remove(path)
