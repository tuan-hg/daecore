"""The index's ``daecore_meta`` key/value table: a read that never provisions it,
and the writes that create it when they first need it.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from uuid import uuid4


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        'CREATE TABLE IF NOT EXISTS daecore_meta (key TEXT PRIMARY KEY, value TEXT)'
    )


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    """Read one metadata value without provisioning schema on a read path."""
    table = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type='table' AND name='daecore_meta'"
    ).fetchone()
    if table is None:
        return None
    row = conn.execute('SELECT value FROM daecore_meta WHERE key = ?', (key,)).fetchone()
    return row['value'] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    _ensure_meta_table(conn)
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
        (key, value),
    )


def delete_meta(conn: sqlite3.Connection, key: str) -> None:
    """Remove one metadata value when a generation no longer owns it."""

    _ensure_meta_table(conn)
    conn.execute('DELETE FROM daecore_meta WHERE key = ?', (key,))


@dataclass(frozen=True)
class IndexWatermark:
    """The instant an index write began, stamped as the index's freshness evidence.

    A build takes it before reading its sources, so a file edited while the build
    runs still reads as newer than the index.
    """

    epoch: int
    micro: float

    @classmethod
    def now(cls) -> IndexWatermark:
        return cls(int(time.time()), time.time())

    def stamp(self, conn: sqlite3.Connection) -> None:
        """Record this instant with a new nonce, which marks the index as rewritten."""
        set_meta(conn, 'indexed_at', str(self.epoch))
        set_meta(conn, 'indexed_at_micro', repr(self.micro))
        set_meta(conn, 'rebuild_nonce', uuid4().hex)
