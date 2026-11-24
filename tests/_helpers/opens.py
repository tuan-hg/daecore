"""Count the times code opens given files for reading, on any thread."""
from __future__ import annotations

import builtins
import io
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _key(file) -> str | None:
    try:
        full = os.fspath(file)
    except TypeError:
        return None
    if isinstance(full, bytes):
        full = os.fsdecode(full)
    # The checked reader opens Windows inputs through extended-length paths.
    if full.startswith('\\\\?\\UNC\\'):
        full = '\\\\' + full[len('\\\\?\\UNC\\'):]
    elif full.startswith('\\\\?\\'):
        full = full[len('\\\\?\\'):]
    return os.path.normcase(os.path.abspath(full))


@contextmanager
def counted_opens(*paths: Path) -> Iterator[Counter[Path]]:
    """Yield a count of the opens of each of ``paths`` made while the block runs.

    Counts Python's `open`, `io.open` and `os.open`, and on Windows the native
    `CreateFile` the checked reader uses. An `os.open` relative to a folder
    descriptor, as the reader opens files on other systems, counts by file name.
    Metadata calls such as `stat` are not opens.
    """
    targets = {_key(path): path for path in paths}
    names = {os.path.normcase(Path(path).name): path for path in paths}
    counts: Counter[Path] = Counter()

    def note(file, dir_fd=None) -> None:
        if dir_fd is not None:
            match = names.get(os.path.normcase(os.path.basename(os.fsdecode(os.fspath(file)))))
        else:
            match = targets.get(_key(file))
        if match is not None:
            counts[match] += 1

    python_open, os_open = io.open, os.open

    def counted_python_open(file, *args, **kwargs):
        if not isinstance(file, int):
            note(file)
        return python_open(file, *args, **kwargs)

    def counted_os_open(path, *args, **kwargs):
        note(path, kwargs.get('dir_fd'))
        return os_open(path, *args, **kwargs)

    builtins.open = io.open = counted_python_open
    os.open = counted_os_open
    create_file = None
    if os.name == 'nt':
        import win32file

        create_file = win32file.CreateFile

        def counted_create_file(name, *args, **kwargs):
            note(name)
            return create_file(name, *args, **kwargs)

        win32file.CreateFile = counted_create_file
    try:
        yield counts
    finally:
        builtins.open = io.open = python_open
        os.open = os_open
        if create_file is not None:
            import win32file

            win32file.CreateFile = create_file
