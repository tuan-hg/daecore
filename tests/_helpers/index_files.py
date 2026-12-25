"""Index files on disk for tests: a readable one, empty ones by number, and what is left of them."""
from __future__ import annotations

import json
import time

from daecore.storage.index import connections
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.pointer import (
    generation_path,
    pointer_path,
)


def valid_db(path):
    """Create a minimal valid encrypted database (passes PRAGMA quick_check).

    Encrypted generations are mandatory, so any artifact that reaches
    ``commit_generation`` must decrypt under the ambient home key. Journal
    mode is flipped off WAL before close so no -wal/-shm sidecars linger —
    several prune tests count sidecar files as their oracle.
    """
    conn = connections.open_db(path)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    finally:
        conn.close()
    return path


def touch_generations(base, numbers):
    """Create empty generation files so read_pointer/prune see them on disk."""
    for n in numbers:
        generation_path(base, n).write_bytes(b'')


def surviving_generations(base):
    prefix = base.name + '.gen-'
    out = set()
    for p in base.parent.glob(base.name + '.gen-*'):
        tail = p.name[len(prefix):]
        if tail.isdigit():
            out.add(int(tail))
    return out


def write_activation_marker(base, *, schema=None):
    selected = _pointer._ACTIVATION_MARKER_SCHEMA if schema is None else schema
    _pointer.generation_activation_marker(base).write_text(
        json.dumps({'schema': selected, 'activated_at': 0.0}),
        encoding='utf-8',
    )


def date_pointer(base, seconds):
    """Date the pointer as if its generation had been selected that long ago."""
    path = pointer_path(base)
    payload = json.loads(path.read_text(encoding='utf-8'))
    path.write_text(json.dumps({**payload, 'created_at': time.time() - seconds}), encoding='utf-8')
