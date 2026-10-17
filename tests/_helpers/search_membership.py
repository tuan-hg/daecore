"""SQLite membership fixtures for server adapter tests that supply ranked output."""
import sqlite3
from types import SimpleNamespace


def membership_connection(corpus=(), memory=(), sealed=()):
    # Tool bodies run on the daemon's timed worker threads.
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    conn.execute(
        'CREATE TABLE chunks(id TEXT, memory_id TEXT, corpus_state TEXT, '
        'invalid_at TEXT, workspace_id TEXT)',
    )
    conn.execute('CREATE VIEW search_occurrences AS SELECT * FROM chunks')
    for rowid in set(corpus) | set(memory) | set(sealed):
        conn.execute(
            'INSERT INTO chunks(rowid, id, memory_id, corpus_state, workspace_id) VALUES(?,?,?,?,?)',
            (rowid, str(rowid), str(rowid) if rowid in memory else None,
             'sealed' if rowid in sealed else 'live', 'ws-local'),
        )
    return conn


def memory_store_stub(**kwargs):
    return SimpleNamespace(
        backend=SimpleNamespace(has_records=lambda: True), **kwargs,
    )
