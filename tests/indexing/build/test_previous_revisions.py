"""The refresh carries unchanged sources' revisions forward from either stored layout."""
from __future__ import annotations

import sqlite3

import pytest

from daecore.retrieval.projection import PreviousSourceRevision, read_previous_source_revisions

SOURCE = 'ab' * 32
CONTENT = 'cd' * 32
OCCURRENCE = 'ef' * 32
TIMESTAMPS = ('observed_at', 'served_from', 'memory_id', 'served_to')

CURRENT_LAYOUT = (
    'CREATE TABLE chunks ('
    ' source_uid_bytes BLOB NOT NULL,'
    ' source_uid TEXT GENERATED ALWAYS AS (lower(hex(source_uid_bytes))) VIRTUAL,'
    ' content_revision_id_bytes BLOB NOT NULL,'
    ' content_revision_id TEXT GENERATED ALWAYS AS (lower(hex(content_revision_id_bytes))) VIRTUAL,'
    ' revision_occurrence_id_bytes BLOB NOT NULL,'
    ' revision_occurrence_id TEXT GENERATED ALWAYS AS (lower(hex(revision_occurrence_id_bytes))) VIRTUAL,'
    ' observed_at TEXT, served_from TEXT, memory_id TEXT, served_to TEXT)'
)
PREVIOUS_LAYOUT = (
    'CREATE TABLE chunks ('
    ' source_uid TEXT NOT NULL, content_revision_id TEXT NOT NULL,'
    ' revision_occurrence_id TEXT NOT NULL,'
    ' observed_at TEXT, served_from TEXT, memory_id TEXT, served_to TEXT)'
)


def _served(ddl: str, identities: tuple[object, object, object]) -> sqlite3.Connection:
    conn = sqlite3.connect(':memory:')
    conn.execute(ddl)
    columns = [row[1] for row in conn.execute('PRAGMA table_info(chunks)')][:3]
    conn.execute(
        f'INSERT INTO chunks ({", ".join(columns)}, {", ".join(TIMESTAMPS)}) '
        'VALUES (?, ?, ?, ?, ?, ?, ?)',
        (*identities, '2026-09-01T00:00:00Z', '2026-09-02T00:00:00Z', None, None),
    )
    conn.execute(
        f'INSERT INTO chunks ({", ".join(columns)}, {", ".join(TIMESTAMPS)}) '
        'VALUES (?, ?, ?, ?, ?, ?, ?)',
        (*identities, '2026-08-01T00:00:00Z', '2026-08-02T00:00:00Z', None, '2026-09-02T00:00:00Z'),
    )
    conn.commit()
    return conn


EXPECTED = {
    SOURCE: PreviousSourceRevision(SOURCE, CONTENT, OCCURRENCE, '2026-09-01T00:00:00Z', '2026-09-02T00:00:00Z'),
}


def test_the_current_layout_yields_hex_identities_from_the_stored_bytes():
    conn = _served(CURRENT_LAYOUT, tuple(bytes.fromhex(value) for value in (SOURCE, CONTENT, OCCURRENCE)))
    assert read_previous_source_revisions(conn) == EXPECTED


def test_a_generation_written_before_the_digest_bytes_layout_still_carries_its_revisions():
    conn = _served(PREVIOUS_LAYOUT, (SOURCE, CONTENT, OCCURRENCE))
    assert read_previous_source_revisions(conn) == EXPECTED


@pytest.mark.parametrize('ddl', [
    'CREATE TABLE chunks (source_uid TEXT, observed_at TEXT, served_from TEXT, memory_id TEXT, served_to TEXT)',
    'CREATE TABLE chunks (source_uid_bytes BLOB, content_revision_id_bytes BLOB, revision_occurrence_id_bytes BLOB)',
])
def test_a_layout_without_the_revision_columns_offers_no_previous_revisions(ddl):
    conn = sqlite3.connect(':memory:')
    conn.execute(ddl)
    assert read_previous_source_revisions(conn) == {}
