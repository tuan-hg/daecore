"""Corpus chunk selection: current corpus rows, with an optional archive state."""
from __future__ import annotations

import sqlite3

import pytest

from daecore.retrieval.selection import ChunkSelection
from tests._helpers.evidence_ids import mem_ref


@pytest.fixture
def chunks():
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE chunks (memory_id TEXT, invalid_at TEXT, corpus_state TEXT)')
    conn.executemany(
        'INSERT INTO chunks(memory_id, invalid_at, corpus_state) VALUES (?, ?, ?)',
        [
            (None, None, 'live'),
            (None, None, 'sealed'),
            (mem_ref('1'), None, None),
            (None, '2026-01-01', 'live'),
        ],
    )
    try:
        yield conn
    finally:
        conn.close()


def _members(conn, *, state):
    selection = ChunkSelection.corpus(state=state)
    return {row[0] for row in conn.execute(
        f'SELECT c.rowid FROM chunks c WHERE {selection.sql}', selection.parameters,
    )}


def test_corpus_selection_keeps_only_current_corpus_rows(chunks) -> None:
    assert _members(chunks, state=None) == {1, 2}


def test_corpus_state_is_an_independent_optional_filter(chunks) -> None:
    assert _members(chunks, state='live') == {1}
    assert _members(chunks, state='sealed') == {2}
