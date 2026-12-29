"""SQLite membership fixtures for server adapter tests that supply ranked output."""
import sqlite3
from contextlib import nullcontext
from types import SimpleNamespace


def membership_connection(corpus=(), memory=(), retired=()):
    from daecore.storage.index.file_ledger import init_file_ledger

    # Tool bodies run on the daemon's timed worker threads.
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    init_file_ledger(conn)
    conn.execute(
        'CREATE TABLE chunks(id TEXT, memory_id TEXT, corpus_state TEXT, '
        'invalid_at TEXT, workspace_id TEXT)',
    )
    # The two indexes selections name when they look for memories or for files.
    conn.execute('CREATE INDEX idx_chunks_memory_id ON chunks(memory_id) WHERE memory_id IS NOT NULL')
    conn.execute('CREATE INDEX idx_chunks_workspace_source ON chunks(workspace_id, memory_id, invalid_at, corpus_state)')
    conn.execute('CREATE VIEW search_occurrences AS SELECT * FROM chunks')
    for rowid in set(corpus) | set(memory) | set(retired):
        conn.execute(
            'INSERT INTO chunks(rowid, id, memory_id, corpus_state, invalid_at, workspace_id) VALUES(?,?,?,?,?,?)',
            (rowid, str(rowid), str(rowid) if rowid in memory else None, 'live',
             '2026-09-09' if rowid in retired else None, 'ws-local'),
        )
    return conn


class StoreReaderStub:
    """A canonical snapshot whose memories were never corrected."""

    def forgotten_predecessors(self, _identity):
        return ()

    def correction_relationships(self, _record_id, **_page):
        return SimpleNamespace(rows=(), total=0, corrections=0)

    def latest_transition_for_record(self, _record_id, **_kwargs):
        return None


def memory_store_stub(*, reader=None, **kwargs):
    """A store with records and no erasures, read through ``reader``."""
    from daecore.memory.canonical.erasure_ledger import LedgerReader

    reader = StoreReaderStub() if reader is None else reader
    return SimpleNamespace(
        database=SimpleNamespace(
            has_records=lambda: True, erasure_generation_floor=lambda: 0,
            publication_generation_floor=lambda: 0, ledger=LedgerReader(), query_snapshot=lambda: nullcontext(reader),
        ),
        **kwargs,
    )
