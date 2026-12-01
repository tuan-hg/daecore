"""Shared reads of published files and checked reads of regular inputs."""
from __future__ import annotations

import hashlib
import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path


class FileChangedError(OSError):
    """The opened input no longer matches the inspected file."""

    # A failure of the moment: the file is read again later, never judged by these bytes.
    cause = 'input_changed'


class FileTooLargeError(OSError):
    """The input holds more bytes than its reader's limit."""


class ReadFailed(Exception):
    """A file's parse stopped for a reason of the moment without an error of its own: what the file says now is
    unknown. ``cause`` names the reason."""

    def __init__(self, cause: str):
        super().__init__(f'the file could not be read now ({cause})')
        self.cause = cause


def lexical_path(path: Path | str) -> Path:
    """Stable absolute identity without consulting a mutable filesystem name."""
    text = os.fspath(path)
    if os.name == 'nt':
        if text.startswith('\\\\?\\UNC\\'):
            text = '\\\\' + text[8:]
        elif text.startswith('\\\\?\\'):
            text = text[4:]
    return Path(os.path.abspath(text))


def _io_path(path: Path) -> Path:
    if os.name != 'nt':
        return path
    text = str(lexical_path(path))
    return Path('\\\\?\\UNC\\' + text[2:] if text.startswith('\\\\') else '\\\\?\\' + text)


@contextmanager
def _rooted_input(path: Path, root: Path):
    """Open a contained file with its directory authority held until close.

    Resolve legitimate in-root aliases once. POSIX then walks from a directory
    descriptor without following another link; Windows holds every directory
    against rename and verifies the final handle before reading any bytes.
    """
    boundary = lexical_path(_io_path(root).resolve(strict=True))
    target = lexical_path(_io_path(path).resolve(strict=True))
    try:
        relative = target.relative_to(boundary)
    except ValueError:
        raise OSError('input resolves outside its authorized root') from None
    if not relative.parts:
        raise OSError('input is not a plain regular file')
    with ExitStack() as stack:
        if os.name != 'nt':
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
            directory = os.open(boundary, flags)
            stack.callback(os.close, directory)
            for component in relative.parts[:-1]:
                directory = os.open(component, flags, dir_fd=directory)
                stack.callback(os.close, directory)
            fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                         dir_fd=directory)
        else:
            import ntsecuritycon
            import win32con
            import win32file

            directory = boundary
            for component in (None, *relative.parts[:-1]):
                if component is not None:
                    directory /= component
                handle = win32file.CreateFile(
                    str(_io_path(directory)), ntsecuritycon.FILE_LIST_DIRECTORY | ntsecuritycon.FILE_READ_ATTRIBUTES,
                    win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE, None,
                    win32con.OPEN_EXISTING,
                    win32file.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT, None,
                )
                stack.callback(handle.Close)
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                actual = lexical_path(win32file.GetFinalPathNameByHandle(handle, 0))
                if (attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                        or not attributes & win32con.FILE_ATTRIBUTE_DIRECTORY or actual != directory):
                    raise FileChangedError('input directory changed while it was opened')
            fd = _open_readonly(target)
            stack.callback(os.close, fd)
            import msvcrt

            actual = lexical_path(win32file.GetFinalPathNameByHandle(msvcrt.get_osfhandle(fd), 0))
            if actual != target:
                raise FileChangedError('input changed while it was opened')
        if os.name != 'nt':
            stack.callback(os.close, fd)
        yield fd


def _open_readonly(path: Path, *, follow_symlinks: bool = False) -> int:
    if os.name != 'nt':
        # NONBLOCK prevents an intervening FIFO replacement from hanging open.
        flags = os.O_RDONLY if follow_symlinks else os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        return os.open(path, flags)
    import msvcrt

    import pywintypes
    import win32con
    import win32file

    # Checked inputs open the link itself, never its device/pipe target.
    flags = 0 if follow_symlinks else win32file.FILE_FLAG_OPEN_REPARSE_POINT
    try:
        handle = win32file.CreateFile(
            str(_io_path(path)), win32con.GENERIC_READ,
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
            None, win32con.OPEN_EXISTING, flags, None,
        )
    except pywintypes.error as exc:
        raise OSError(None, exc.strerror, str(path), exc.winerror) from exc
    try:
        descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | os.O_BINARY)
    except BaseException:
        handle.Close()
        raise
    handle.Detach()
    return descriptor


@contextmanager
def open_shared_read(path: Path | str):
    """Read a trusted published file without excluding native rename handles.

    Like ordinary binary open, this follows file links and holds one file
    until close. Windows replacement may still wait for that close under the
    publisher's bounded retry. Inputs requiring containment, size or
    unchanged-path proof use checked reads.
    """
    fd = _open_readonly(Path(path), follow_symlinks=True)
    try:
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            yield stream
    finally:
        os.close(fd)


def regular_file_stamp(info: os.stat_result) -> tuple[int, int, int, int]:
    """Identity and content-change metadata shared by reads and file caches."""
    # Windows path stat and handle stat differ in their ctime interpretation.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _require_regular(info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise OSError('input is not a plain regular file')


@contextmanager
def open_checked_regular(path: Path | str, *, max_bytes: int | None = None, root: Path | None = None):
    """Hold a stable regular input; an optional root binds containment to handles.

    Callers must read at most the opened size (or their smaller byte budget).
    A growing input is never an instruction to keep reading indefinitely.
    """
    target = _io_path(Path(path))
    if root is not None:
        try:
            with _rooted_input(target, Path(root)) as fd:
                opened = os.fstat(fd)
                _require_regular(opened)
                if max_bytes is not None and opened.st_size > max_bytes:
                    raise FileTooLargeError('input exceeds its byte limit')
                yield fd
                if regular_file_stamp(os.fstat(fd)) != regular_file_stamp(opened):
                    raise FileChangedError('input changed while it was read')
        except Exception as exc:
            if os.name == 'nt':
                import pywintypes

                if isinstance(exc, pywintypes.error):
                    raise OSError(f'could not open authorized source: {exc}') from exc
            raise
        return
    before = target.lstat()
    _require_regular(before)
    if max_bytes is not None and before.st_size > max_bytes:
        raise FileTooLargeError('input exceeds its byte limit')
    fd = _open_readonly(target)
    try:
        opened = os.fstat(fd)
        _require_regular(opened)
        if regular_file_stamp(before) != regular_file_stamp(opened):
            raise FileChangedError('input changed while it was opened')
        yield fd
        if (regular_file_stamp(os.fstat(fd)) != regular_file_stamp(opened)
                or regular_file_stamp(target.lstat()) != regular_file_stamp(opened)):
            raise FileChangedError('input changed while it was read')
    finally:
        os.close(fd)


def _bounded_chunks(fd: int, max_bytes: int):
    remaining = max_bytes + 1
    while remaining:
        chunk = os.read(fd, min(remaining, 64 * 1024))
        if not chunk:
            return
        remaining -= len(chunk)
        if remaining == 0:
            raise FileTooLargeError('input exceeds its byte limit')
        yield chunk


def read_bounded_regular(path: Path | str, *, max_bytes: int, root: Path | None = None) -> bytes:
    """Read at most a fixed budget and reject replacement or growth during read."""
    return read_regular_observation(path, max_bytes=max_bytes, root=root)[0]


def read_regular_observation(path: Path | str, *, max_bytes: int, root: Path | None = None):
    """Bind bounded bytes to the metadata of the actual opened file."""
    with open_checked_regular(path, max_bytes=max_bytes, root=root) as fd:
        stamp = regular_file_stamp(os.fstat(fd))
        data = b''.join(_bounded_chunks(fd, max_bytes))
    return data, stamp


def copy_bounded_regular(source: Path | str, target: Path | str, *, max_bytes: int,
                         root: Path | None = None) -> str:
    """Copy into an exclusively created private file and hash the copied bytes."""
    from daecore.private_files import control_directory, open_private

    target = lexical_path(target)
    with control_directory(target.parent, trusted=True) as parent, open_checked_regular(
        source, max_bytes=max_bytes, root=root,
    ) as fd:
        output = (open_private(target) if os.name == 'nt' else
                  os.open(target.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent))
        with os.fdopen(output, 'wb') as stream:
            digest = hashlib.sha256()
            for chunk in _bounded_chunks(fd, max_bytes):
                stream.write(chunk)
                digest.update(chunk)
            stream.flush()
            os.fsync(stream.fileno())
    return digest.hexdigest()


__all__ = ['FileChangedError', 'FileTooLargeError', 'ReadFailed', 'lexical_path', 'regular_file_stamp', 'open_checked_regular', 'open_shared_read',
           'read_bounded_regular', 'read_regular_observation', 'copy_bounded_regular']
