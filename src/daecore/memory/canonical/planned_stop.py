"""What a planned stop of the service says about the memory store, for the next start.

A start checks every row of the store before anything reads it, which takes
seconds on a large one. A stop that closed a store its own service had checked
records the file exactly as it left it. The next start may then read that same
unchanged file at once, and check it again beside those reads before any write.
Reading the record spends it, so a service that crashes leaves none of its own,
and the file must match exactly whoever wrote the record. It also names the
runtime that stopped: another version first does its own upkeep.
"""
from __future__ import annotations

import json
from pathlib import Path

RECORD_FILENAME = '.store.stopped.json'
_FIELDS = ('runtime', 'device', 'inode', 'bytes', 'modified_ns')


def _state(store_path: Path) -> dict[str, str | int] | None:
    """The store file as it stands; None while a write log could still change it."""
    try:
        if store_path.with_name(store_path.name + '-wal').stat().st_size:
            return None
    except FileNotFoundError:
        pass
    from daecore.memory.canonical.record_holds import runtime_identity

    info = store_path.stat()
    return dict(zip(_FIELDS, (runtime_identity(), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns),
                    strict=True))


def record(store_path: Path, *, owner_home: Path) -> None:
    """Describe a store this process has checked and closed."""
    from daecore._atomic_file import publish_bytes

    state = _state(store_path)
    if state is not None:
        publish_bytes(store_path.with_name(RECORD_FILENAME), json.dumps(state).encode('ascii'), owner_home=owner_home)


def take(store_path: Path) -> tuple[int, int] | None:
    """Spend the record; the file's identity if it is still exactly the one described, else None."""
    from daecore.file_read import read_bounded_regular

    path = store_path.with_name(RECORD_FILENAME)
    try:
        payload = read_bounded_regular(path, max_bytes=1024)
        path.unlink()  # A record that cannot be spent is not used.
        saved, state = json.loads(payload), _state(store_path)
    except (OSError, ValueError):
        return None
    return (state['device'], state['inode']) if state is not None and saved == state else None


__all__ = ['RECORD_FILENAME', 'record', 'take']
