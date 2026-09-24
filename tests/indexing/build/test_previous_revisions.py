"""The refresh carries unchanged sources' revisions forward from either stored layout."""
from __future__ import annotations

import sqlite3

import pytest

from daecore.retrieval.projection import (
    CorpusProjectionError,
    PreviousSourceRevision,
    read_previous_source_revisions,
)

SOURCE = 'ab' * 32
CONTENT = 'cd' * 32
OCCURRENCE = 'ef' * 32

_IDENTITIES = (
    ' source_uid_bytes BLOB NOT NULL,'
    ' source_uid TEXT GENERATED ALWAYS AS (lower(hex(source_uid_bytes))) VIRTUAL,'
    ' content_revision_id_bytes BLOB NOT NULL,'
    ' content_revision_id TEXT GENERATED ALWAYS AS (lower(hex(content_revision_id_bytes))) VIRTUAL,'
    ' revision_occurrence_id_bytes BLOB NOT NULL,'
    ' revision_occurrence_id TEXT GENERATED ALWAYS AS (lower(hex(revision_occurrence_id_bytes))) VIRTUAL,'
)
CURRENT_LAYOUT = (
    'CREATE TABLE chunks (' + _IDENTITIES +
    ' updated_at TEXT NOT NULL, written_at INTEGER NOT NULL, memory_id TEXT)'
)
# The installed previous layout names the same first-seen instant observed_at
# and keeps a withdrawn revision behind served_to.
PREVIOUS_LAYOUT = (
    'CREATE TABLE chunks (' + _IDENTITIES +
    ' observed_at TEXT, served_from TEXT, memory_id TEXT, served_to TEXT)'
)
_IDENTITY_VALUES = tuple(bytes.fromhex(value) for value in (SOURCE, CONTENT, OCCURRENCE))
_IDENTITY_COLUMNS = 'source_uid_bytes, content_revision_id_bytes, revision_occurrence_id_bytes'

EXPECTED = {SOURCE: PreviousSourceRevision(SOURCE, CONTENT, OCCURRENCE, '2026-09-01T00:00:00.000000Z')}


def test_the_current_layout_carries_each_revision_and_its_first_seen_time():
    conn = sqlite3.connect(':memory:')
    conn.execute(CURRENT_LAYOUT)
    conn.execute(
        f'INSERT INTO chunks ({_IDENTITY_COLUMNS}, updated_at, written_at, memory_id) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        (*_IDENTITY_VALUES, '2026-09-01T00:00:00.000000Z', 1, None),
    )
    assert read_previous_source_revisions(conn) == EXPECTED
    # A memory projection is not a competing source revision.
    conn.execute(
        f'INSERT INTO chunks ({_IDENTITY_COLUMNS}, updated_at, written_at, memory_id) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        (*_IDENTITY_VALUES, '2026-09-02T00:00:00.000000Z', 2, 'memory-row'),
    )
    assert read_previous_source_revisions(conn) == EXPECTED
    conn.execute('UPDATE chunks SET memory_id=NULL WHERE memory_id IS NOT NULL')
    with pytest.raises(CorpusProjectionError, match='multiple served revisions'):
        read_previous_source_revisions(conn)


def test_the_installed_previous_layout_still_carries_its_revisions():
    conn = sqlite3.connect(':memory:')
    conn.execute(PREVIOUS_LAYOUT)
    insert = (
        f'INSERT INTO chunks ({_IDENTITY_COLUMNS}, observed_at, served_from, memory_id, served_to) '
        'VALUES (?, ?, ?, ?, ?, ?, ?)'
    )
    conn.execute(insert, (*_IDENTITY_VALUES, '2026-09-01T00:00:00.000000Z',
                          '2026-09-01T00:00:00.000000Z', None, None))
    # A withdrawn revision of the same source is history, not the current one.
    conn.execute(insert, (*_IDENTITY_VALUES, '2026-08-01T00:00:00.000000Z',
                          '2026-08-01T00:00:00.000000Z', None, '2026-09-01T00:00:00.000000Z'))
    assert read_previous_source_revisions(conn) == EXPECTED


@pytest.mark.parametrize('ddl', [
    'CREATE TABLE chunks (source_uid TEXT, updated_at TEXT, written_at INTEGER, memory_id TEXT)',
    'CREATE TABLE chunks (source_uid_bytes BLOB, content_revision_id_bytes BLOB, revision_occurrence_id_bytes BLOB)',
])
def test_a_layout_without_the_revision_columns_offers_no_previous_revisions(ddl):
    conn = sqlite3.connect(':memory:')
    conn.execute(ddl)
    assert read_previous_source_revisions(conn) == {}
