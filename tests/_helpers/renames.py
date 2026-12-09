"""Read an intercepted `os.replace`, `os.rename` or `os.link` call the same way on every system.

Windows callers pass two full paths. On other systems the product names each file within a
directory it holds open and passes that directory as `src_dir_fd` or `dst_dir_fd`. A fake that
compares the destination with a path, or opens the source by its name, is therefore wrong there:
it never matches, or reads a file of that name in the working directory.

A fake takes the call as `(source, destination, **directories)`, asks these functions, and passes
`**directories` on to the real function. A fake that runs in a child process imports this module
there, as the test does here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def lands_at(destination, target: Path, *, dst_dir_fd: int | None = None, **_directories) -> bool:
    """Whether the intercepted call puts its file at ``target``."""
    if dst_dir_fd is None:
        return Path(destination) == Path(target)
    return (os.fspath(destination) == Path(target).name
            and os.path.samestat(os.fstat(dst_dir_fd), os.stat(Path(target).parent)))


def lands_in(destination, folder: Path, *, dst_dir_fd: int | None = None, **_directories) -> bool:
    """Whether the intercepted call puts its file directly inside ``folder``."""
    if dst_dir_fd is None:
        return Path(destination).parent == Path(folder)
    try:
        return os.path.samestat(os.fstat(dst_dir_fd), os.stat(folder))
    except FileNotFoundError:
        return False


def source_path(source, *, src_dir_fd: int | None = None, **_directories) -> Path:
    """The full path of the file the intercepted call takes its bytes from."""
    if src_dir_fd is None:
        return Path(source)
    if sys.platform == 'darwin':
        import fcntl

        held = os.fsdecode(fcntl.fcntl(src_dir_fd, fcntl.F_GETPATH, bytes(1024)).split(b'\0', 1)[0])
    else:
        held = os.readlink(f'/proc/self/fd/{src_dir_fd}')
    return Path(held) / source


def source_bytes(source, *, src_dir_fd: int | None = None, **_directories) -> bytes:
    """The bytes of the file the intercepted call is about to put in place."""
    descriptor = os.open(source, os.O_RDONLY | getattr(os, 'O_BINARY', 0), dir_fd=src_dir_fd)
    with os.fdopen(descriptor, 'rb') as stream:
        return stream.read()
