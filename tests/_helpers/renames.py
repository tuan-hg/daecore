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
from pathlib import Path


def lands_at(destination, target: Path, *, dst_dir_fd: int | None = None, **_directories) -> bool:
    """Whether the intercepted call puts its file at ``target``."""
    if dst_dir_fd is None:
        return Path(destination) == Path(target)
    return (os.fspath(destination) == Path(target).name
            and os.path.samestat(os.fstat(dst_dir_fd), os.stat(Path(target).parent)))


def source_bytes(source, *, src_dir_fd: int | None = None, **_directories) -> bytes:
    """The bytes of the file the intercepted call is about to put in place."""
    descriptor = os.open(source, os.O_RDONLY | getattr(os, 'O_BINARY', 0), dir_fd=src_dir_fd)
    with os.fdopen(descriptor, 'rb') as stream:
        return stream.read()
