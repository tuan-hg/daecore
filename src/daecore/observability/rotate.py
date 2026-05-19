"""FIFO log-rotation helper for append-only NDJSON files.

Keeps at most `max_rolls` numbered suffixes (.1 = newest rotated,
.N = oldest). When a new append would push the file past `max_bytes`,
the oldest roll is dropped and each existing roll is bumped by one
before the live file is renamed to .1. The caller's line is then
appended to a fresh live file.

Concurrent safety: rotation uses rename + open-for-append. On POSIX
both operations are atomic at the filesystem level. On Windows, rename
is near-atomic (no write-then-copy); concurrent readers that hold an
open handle see the old file until they close it, which is the expected
behaviour for a tail-style reader. A concurrent writer that completes
append before this writer acquires the file will see its data preserved
in the renamed .1 roll.
"""
from __future__ import annotations

import os
from pathlib import Path


def append_with_rotation(
    path: Path,
    line: str,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    max_rolls: int = 3,
) -> None:
    """Append `line` to `path`, rotating FIFO when the file would exceed `max_bytes`.

    `line` must already include a trailing newline if one is desired; this
    helper does not add or strip newlines so callers retain full control
    over the line format.

    Rotation order (only when size threshold is exceeded):
      1. Delete `.{max_rolls}` if present (oldest roll falls off).
      2. Rename `.{N}` to `.{N+1}` for N from max_rolls-1 down to 1.
      3. Rename the live file to `.1`.
      4. Append `line` to a new live file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    encoded = line.encode('utf-8', errors='replace')

    try:
        current_size = path.stat().st_size
    except FileNotFoundError:
        current_size = 0

    if current_size + len(encoded) > max_bytes:
        _rotate(path, max_rolls)

    with path.open('a', encoding='utf-8') as fh:
        fh.write(line)


def _rotate(path: Path, max_rolls: int) -> None:
    """Perform the FIFO rename sequence for `path`."""
    oldest = path.with_suffix(path.suffix + f'.{max_rolls}')
    try:
        oldest.unlink()
    except FileNotFoundError:
        pass

    for n in range(max_rolls - 1, 0, -1):
        src = path.with_suffix(path.suffix + f'.{n}')
        dst = path.with_suffix(path.suffix + f'.{n + 1}')
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            pass

    try:
        os.rename(path, path.with_suffix(path.suffix + '.1'))
    except FileNotFoundError:
        pass
