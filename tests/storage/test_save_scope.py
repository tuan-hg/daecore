"""A file save updates its document and dependent citations; a memory save its own rows.

Unrelated documents and memories are left alone.
"""

from __future__ import annotations

import dataclasses
import hashlib
from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.records.citations import CitationTarget, DocumentTarget, build_citation_entry
from daecore.storage.index import connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from daecore.time_utils import utc_now
from tests._helpers.annotations import make_annotation
from tests._helpers.records import make_record
from tests._helpers.serving_index import create_index

DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
FILES = 50
# Each table with the column naming the document or memory a row belongs to.
DOCUMENT_ROWS = {
    'documents': 'id', 'document_outline': 'document_id', 'document_anchors': 'document_id',
    'document_links': 'document_id', 'link_keys': 'source_id',
}
MEMORY_ROWS = {
    'memory_link_owners': 'memory_id', 'memory_links': 'memory_id', 'link_keys': 'source_id',
    'citation_statuses': 'memory_id',
}


def _text(number, extra=''):
    return f'# File {number}\n\nThe words of file {number}.{extra} Back to [the hub](hub.md).\n'


def _write(conn, path, text):
    write_document(conn, IndexedDocument(
        workspace_id='ws-a', source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))
    conn.commit()


def _citing(number):
    text = _text(number)
    record = make_record(f'File {number} says its words; see [file {number}](docs/f{number}.md).')
    target = CitationTarget(id=document_id('ws-a', f'docs/f{number}.md'), content='', document=DocumentTarget(
        scope='ws-a', path=f'docs/f{number}.md', outline=outline_document(text, markdown=True),
        input_digest=hashlib.sha256(text.encode()).hexdigest(),
    ))
    return dataclasses.replace(record, citations=[build_citation_entry(
        source_record=record, target=target, source_quote=None, target_quote=f'The words of file {number}.',
        now=utc_now(),
    )])


@pytest.fixture
def index(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        _write(conn, 'docs/hub.md', '# Hub\n\nEverything links here.\n')
        for number in range(FILES):
            _write(conn, f'docs/f{number}.md', _text(number))
        records = [_citing(number) for number in range(FILES)]
        for record in records:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
        conn.commit()
        yield conn, records


def _rows(conn, tables):
    return {
        table: {tuple(row) for row in conn.execute(f'SELECT * FROM {table}')}
        for table in tables
    }


def _changed(before, after, tables, conn):
    """Each table's changed rows, by the owner column's value."""
    changed = {}
    for table, column in tables.items():
        names = [row[1] for row in conn.execute(f'PRAGMA table_info({table})')]
        owner = names.index(column)
        changed[table] = {row[owner] for row in before[table] ^ after[table]}
    return changed


def _watch_writes(conn, tables):
    """Record row writes, including rewrites that leave identical final data."""
    conn.execute('CREATE TEMP TABLE observed_writes (owner TEXT)')
    for table, column in tables.items():
        for action in ('INSERT', 'UPDATE', 'DELETE'):
            row = 'old' if action == 'DELETE' else 'new'
            conn.execute(
                f'CREATE TEMP TRIGGER observe_{table}_{action} AFTER {action} ON {table} '
                f'BEGIN INSERT INTO observed_writes VALUES ({row}.{column}); END',
            )


def _written_owners(conn):
    return {row[0] for row in conn.execute('SELECT DISTINCT owner FROM observed_writes')}


def test_a_file_save_rewrites_its_own_rows_and_judges_again_only_the_citations_it_decides(index):
    conn, records = index
    tables = {**DOCUMENT_ROWS, 'citation_statuses': 'cited_document_id'}
    before = _rows(conn, tables)
    edited = document_id('ws-a', 'docs/f7.md')
    _watch_writes(conn, tables)
    _write(conn, 'docs/f7.md', _text(7, ' A new sentence.'))
    assert _written_owners(conn) == {edited}
    changed = _changed(before, _rows(conn, tables), tables, conn)
    # Its link moved within it and kept its target, so the keys stay as they were.
    assert changed == {
        'documents': {edited}, 'document_outline': {edited}, 'document_anchors': set(),
        'document_links': {edited}, 'link_keys': set(), 'citation_statuses': {edited},
    }
    status = conn.execute(
        'SELECT memory_id, history, status FROM citation_statuses WHERE cited_document_id = ? ORDER BY history',
        (edited,),
    ).fetchall()
    # Both visibility policies must refresh, with no duplicate or missing view.
    assert [tuple(row) for row in status] == [(records[7].id, 0, 'modified'), (records[7].id, 1, 'modified')]


def test_a_memory_save_touches_only_its_own_rows(index):
    conn, records = index
    before = _rows(conn, MEMORY_ROWS)
    _watch_writes(conn, MEMORY_ROWS)
    # A new note with a link, and the body's citation dropped.
    saved = dataclasses.replace(
        records[3], citations=[], metadata={'annotations': [make_annotation('And [more](docs/f4.md).')]},
    )
    index_projection.project_record(conn, saved, [0.25] * DIMENSIONS)
    conn.commit()
    assert _written_owners(conn) == {records[3].id}
    changed = _changed(before, _rows(conn, MEMORY_ROWS), MEMORY_ROWS, conn)
    assert changed == {table: {records[3].id} for table in MEMORY_ROWS}
