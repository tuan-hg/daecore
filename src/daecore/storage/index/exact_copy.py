"""Whether a database file holds the whole database, and an exact copy of it, proved by reading it back."""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from pathlib import Path

from daecore import file_probe
from daecore.file_hash import sha256_file

_BLOCK_BYTES = 4 << 20
_CHILD = (
    'from pathlib import Path\n'
    'from daecore.storage.index.exact_copy import copy_exactly\n'
    'copy_exactly(Path(sys.argv[1]), Path(sys.argv[2]))\n'
)


def is_plain_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400


def journal_may_hold_pages(path: Path) -> bool:
    """Whether a log beside the database may hold newer pages than the database file itself."""
    beside = (file_probe.path_stat(Path(str(path) + suffix), follow_symlinks=False) for suffix in ('-wal', '-journal'))
    return any(info is not None and (info.st_size or not is_plain_file(info)) for info in beside)


def copy_exactly(source: Path, target: Path) -> None:
    """Write a new file with the same bytes, flushed to the disk. A failed copy leaves no file."""
    digest = hashlib.sha256()
    with source.open('rb') as original, target.open('xb') as copy:
        try:
            while block := original.read(_BLOCK_BYTES):
                digest.update(block)
                copy.write(block)
            copy.flush()
            os.fsync(copy.fileno())
        except BaseException:
            copy.close()  # Windows cannot remove an open file.
            target.unlink(missing_ok=True)
            raise
    if sha256_file(target) != digest.hexdigest():
        target.unlink()
        raise OSError(f'the copy of {source.name} reads back differently from its original')


def copy_open_database(source: Path, target: Path) -> None:
    """Copy a database that this process has open.

    On Unix, closing any handle of a file releases all locks that the process holds on it, SQLite's too. There
    another process makes the copy.
    """
    if os.name == 'nt':
        copy_exactly(source, target)
    else:
        copy_in_child(source, target)


def copy_in_child(source: Path, target: Path) -> None:
    from daecore.relay_support.environment import child_environment
    from daecore.subprocesses import no_window_kwargs, python_command

    done = subprocess.run([*python_command(_CHILD), str(source), str(target)], env=child_environment(),
                          stdin=subprocess.DEVNULL, capture_output=True, check=False, **no_window_kwargs())
    if done.returncode:
        detail = done.stderr.decode('utf-8', 'replace').strip().splitlines()
        raise OSError(f'the index could not be copied: {detail[-1] if detail else f"exit {done.returncode}"}')
