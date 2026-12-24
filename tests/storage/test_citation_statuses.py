"""Cached citation statuses: judged again by every writer that changes a citation or its document.

After any mix of document writes, deletions and memory projections, each row
must be what reading its citation now finds, so readers can serve it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from contextlib import closing

import numpy as np
import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.records.citations import (
    CitationTarget,
    DocumentTarget,
    build_citation_entry,
    record_binding,
)
from daecore.memory.records.coordinates import Origin
from daecore.retrieval.build.memory import clear_projected_memory_rows, project_memory_records
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.citation_reading import NOT_AVAILABLE, IndexCitationView
from daecore.storage.index.document_reads import document_input_digest
from daecore.storage.index.document_schema import document_integrity_faults
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from daecore.time_utils import utc_now
from tests._helpers.annotations import make_annotation
from tests._helpers.records import make_record
from tests._helpers.serving_index import create_index
from tests._helpers.unquoted_citations import citation_entry

NOTES = (
    '# Deploys\n\nRebuild the index before every deploy.\n\nThen restart the daemon.\n\n'
    '## Rollback\n\nRestore the last generation.\n'
)
QUOTE = 'Rebuild the index before every deploy.'
SECTION_EDIT = NOTES.replace('Then restart', 'Then stop and restart')
WORDS_GONE = NOTES.replace('before every deploy', 'after every deploy')
DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
STATUS_FAULTS = {
    'citation status without its memory',
    'citation status judged against another revision',
    'present cited document judged elsewhere',
}


def _write(conn, path, text=NOTES):
    write_document(conn, IndexedDocument(
        workspace_id='ws-a', source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))
    conn.commit()


def _write_records(conn, path, data):
    write_document(conn, IndexedDocument(
        workspace_id='ws-a', source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(data).hexdigest(), outline=None, record_units=(data.decode('utf-8'),),
    ))
    conn.commit()


def _delete(conn, path):
    delete_document(conn, 'ws-a', path)
    conn.commit()


def _target(path='docs/deploy.md', text=NOTES, *, entry=None):
    """A workspace file as it was when an agent cited it."""
    return CitationTarget(id=document_id('ws-a', path), content='', document=DocumentTarget(
        scope='ws-a', path=path, outline=outline_document(text, markdown=True),
        input_digest=hashlib.sha256(text.encode()).hexdigest(), entry=entry,
    ))


def _cite(record, target, quote):
    return build_citation_entry(
        source_record=record, target=target, source_quote=None, target_quote=quote, now=utc_now(),
    )


def _citing(content, *cited):
    """An owned memory whose body cites each ``(target, quote)``."""
    record = make_record(content)
    return dataclasses.replace(record, citations=[_cite(record, target, quote) for target, quote in cited])


def _project(conn, record):
    index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
    conn.commit()


def _rows(conn):
    return {str(row['edge_id']): dict(row) for row in conn.execute('SELECT * FROM citation_statuses')}


def _agrees(conn):
    """Every cached row is what reading its citation now finds."""
    view = IndexCitationView(conn, None)
    for edge, row in _rows(conn).items():
        now = view.read(json.loads(row['locator']), quote=row['quote'])
        heading = tuple(json.loads(row['heading'])) if row['heading'] is not None else None
        span = (row['span_start'], row['span_end']) if row['span_start'] is not None else None
        assert (row['status'], row['resolved_document_id'], heading, span) == (
            now.status, now.document_id, now.heading, now.span,
        ), edge
        revision = bytes(row['target_revision']).hex() if row['target_revision'] is not None else None
        assert revision == (document_input_digest(conn, now.document_id) if now.document_id else None), edge


def _read(conn, entry, visible=None):
    return IndexCitationView(conn, visible).read(
        entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
    )


def test_a_cached_move_is_served_without_reading_the_document_again(index, monkeypatch):
    record = _citing('Follow the release instructions.', (_target(), QUOTE))
    _write(index, 'docs/live.md')
    _project(index, record)
    entry = record.citations[0]
    assert index.execute('SELECT count(*) FROM citation_statuses WHERE edge_id=?', (entry['edge_id'],)).fetchone()[0] == 1
    _agrees(index)

    def unexpected_parse(*_args):
        raise AssertionError('a policy-matched cache read reparsed the document')

    monkeypatch.setattr('daecore.storage.index.citation_reading.read_locator', unexpected_parse)
    view = IndexCitationView(index, ('ws-a',))
    view.prefetch([entry])
    reading = view.cached(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'])
    assert reading is not None
    assert (reading.status, reading.moved) == ('current', True)


@pytest.mark.parametrize('ambiguous_before', [False, True])
def test_a_changed_workspace_boundary_invalidates_cached_judgments_until_reprojection(index, ambiguous_before):
    from daecore.storage.index.citation_reading import write_citation_statuses

    record = _citing('Follow the deployment instructions.', (_target(), QUOTE))
    _write(index, 'private/moved.md')
    if ambiguous_before:
        _write(index, 'public/moved.md')
    _project(index, record)
    entry = record.citations[0]
    assert _read(index, entry).status == ('stale' if ambiguous_before else 'current')
    expected = 'current' if ambiguous_before else 'stale'
    roots = {'ws-a': 'C:/work', 'ws-private': 'C:/work/private'}
    view = IndexCitationView(index, ('ws-a',), roots=roots)
    assert view.cached(entry['target_binding'], quote=QUOTE, edge_id=entry['edge_id']) is None
    assert view.read(entry['target_binding'], quote=QUOTE).status == expected
    write_citation_statuses(index, record.id, [('body', entry)], citing_scope=None, roots=roots)
    view = IndexCitationView(index, ('ws-a',), roots=roots)
    assert view.cached(entry['target_binding'], quote=QUOTE, edge_id=entry['edge_id']).status == expected


def test_body_citations_of_documents_are_cached_and_nothing_else(index):
    _write(index, 'docs/deploy.md')
    other = make_record('Another memory the body cites.')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    record = dataclasses.replace(record, citations=[
        *record.citations,
        _cite(record, CitationTarget(id=other.id, content=other.content, binding=record_binding(other)), None),
    ], metadata={'annotations': [make_annotation('A note names docs/deploy.md and cites nothing.')]})
    _project(index, record)

    rows = _rows(index)
    assert {edge: (row['owner'], row['status']) for edge, row in rows.items()} == {
        record.citations[0]['edge_id']: ('body', 'current'),
    }
    _agrees(index)


def test_imported_memory_contributes_no_document_citations():
    note = make_annotation('Operator context for this passage.')
    imported = make_record('A mirrored passage.', origin=Origin.IMPORTED, metadata={'annotations': [note]})
    assert list(index_projection.document_citations(imported)) == []


def test_every_document_change_judges_again_the_citations_it_touches(index):
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    edge = record.citations[0]['edge_id']
    cited, archive = document_id('ws-a', 'docs/deploy.md'), document_id('ws-a', 'docs/archive/deploy.md')
    _write(index, 'docs/deploy.md')
    _project(index, record)

    def state():
        _agrees(index)
        row = _rows(index)[edge]
        return row['status'], row['resolved_document_id']

    assert state() == ('current', cited)
    # Outside the cited section, then inside it, then the quoted words go and come back.
    _write(index, 'docs/deploy.md', NOTES.replace('Restore the last', 'Restore the previous'))
    assert state() == ('current', cited)
    _write(index, 'docs/deploy.md', SECTION_EDIT)
    assert state() == ('modified', cited)
    _write(index, 'docs/deploy.md', WORDS_GONE)
    assert state() == ('stale', cited)
    _write(index, 'docs/deploy.md')
    assert state() == ('current', cited)
    # Moved unchanged, then copied, then one copy edited, then the move undone.
    _delete(index, 'docs/deploy.md')
    assert state() == ('stale', None)
    _write(index, 'docs/archive/deploy.md')
    assert state() == ('current', archive)
    _write(index, 'docs/other.md')
    assert state() == ('stale', None)
    _write(index, 'docs/other.md', NOTES + '\nEdited.\n')
    assert state() == ('current', archive)
    _delete(index, 'docs/archive/deploy.md')
    assert state() == ('stale', None)
    _write(index, 'docs/deploy.md')
    assert state() == ('current', cited)


@pytest.mark.parametrize('edit_first', [True, False])
def test_an_edit_and_a_memory_save_agree_in_either_order(index, edit_first):
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _write(index, 'docs/deploy.md')
    if edit_first:
        _write(index, 'docs/deploy.md', SECTION_EDIT)
        _project(index, record)
    else:
        _project(index, record)
        _write(index, 'docs/deploy.md', SECTION_EDIT)
    _agrees(index)
    assert [row['status'] for row in _rows(index).values()] == ['modified']


def test_status_and_document_changes_commit_and_roll_back_together(index):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)
    before = _rows(index)
    path = next(row[2] for row in index.execute('PRAGMA database_list') if row[1] == 'main')
    with closing(connections.open_db_readonly(path, allow_wal=True)) as reader:
        reader.execute('BEGIN')
        assert _read(reader, record.citations[0]).status == 'current'
        write_document(index, IndexedDocument(
            workspace_id='ws-a', source_path='docs/deploy.md', corpus_state='live',
            input_sha256=hashlib.sha256(WORDS_GONE.encode()).hexdigest(),
            outline=outline_document(WORDS_GONE, markdown=True),
        ))
        assert _read(index, record.citations[0]).status == 'stale'
        index.rollback()
        assert _rows(index) == before
        _agrees(index)
        _write(index, 'docs/deploy.md', WORDS_GONE)
        assert _read(index, record.citations[0]).status == 'stale'
        assert _read(reader, record.citations[0]).status == 'current'
        reader.rollback()
        assert _read(reader, record.citations[0]).status == 'stale'


def test_a_records_file_citation_follows_its_bytes(index):
    data = b'{"id": 1}\n'
    _write_records(index, 'data/rows.jsonl', data)
    target = CitationTarget(id=document_id('ws-a', 'data/rows.jsonl'), content='', document=DocumentTarget(
        scope='ws-a', path='data/rows.jsonl', outline=None, input_digest=hashlib.sha256(data).hexdigest(),
    ))
    record = _citing('The rows file holds one row.', (target, None))
    _project(index, record)

    def state():
        _agrees(index)
        (row,) = _rows(index).values()
        return row['status'], row['resolved_document_id']

    assert state() == ('current', target.id)
    _write_records(index, 'data/rows.jsonl', b'{"id": 2}\n')
    assert state() == ('modified', target.id)
    _delete(index, 'data/rows.jsonl')
    _write_records(index, 'data/moved.jsonl', data)
    assert state() == ('current', document_id('ws-a', 'data/moved.jsonl'))


def test_the_reader_serves_the_row_that_describes_the_citation(index):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)
    entry = record.citations[0]
    index.execute("UPDATE citation_statuses SET status = 'modified'")
    assert _read(index, entry).status == 'modified'
    assert IndexCitationView(index, None).read(entry['target_binding'], quote=QUOTE).status == 'current'
    # A reader who may not see the scope learns nothing, cached or not.
    assert _read(index, entry, ('ws-b',)) is NOT_AVAILABLE


@pytest.mark.parametrize('tamper', [
    # Judged against another revision of the file it names.
    "UPDATE citation_statuses SET status = 'modified', target_revision = randomblob(32)",
    # Recorded as finding no file, though the cited file is there.
    "UPDATE citation_statuses SET status = 'stale', resolved_document_id = NULL, "
    'target_revision = NULL, heading = NULL, span_start = NULL, span_end = NULL, heading_entry = NULL',
])
def test_a_row_its_document_has_moved_past_is_judged_again_on_read(index, tamper):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)
    index.execute(tamper)
    reading = _read(index, record.citations[0])
    assert (reading.status, reading.document_id) == ('current', document_id('ws-a', 'docs/deploy.md'))


def test_a_recited_locator_is_judged_now_until_its_memory_is_projected_again(index):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)
    _write(index, 'docs/deploy.md', SECTION_EDIT)
    assert _read(index, record.citations[0]).status == 'modified'
    # Re-citing the same words keeps the edge but records the file as it is now.
    recited = _cite(record, _target(text=SECTION_EDIT), QUOTE)
    assert recited['edge_id'] == record.citations[0]['edge_id']
    assert recited['target_binding'] != record.citations[0]['target_binding']
    assert _read(index, recited).status == 'current'
    _project(index, dataclasses.replace(record, citations=[recited]))
    _agrees(index)
    assert [row['status'] for row in _rows(index).values()] == ['current']


def test_prefetch_preserves_missing_recited_and_hidden_cache_results(index):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)
    _write(index, 'docs/deploy.md', SECTION_EDIT)
    entry = record.citations[0]
    recited = _cite(record, _target(text=SECTION_EDIT), QUOTE)
    missing = _citing('An unprojected citation.', (_target(), QUOTE)).citations[0]
    view = IndexCitationView(index, ('ws-a',))
    view.prefetch((entry, recited, missing))

    def cached(reader, citation):
        return reader.cached(citation['target_binding'], quote=citation['target_quote'], edge_id=citation['edge_id'])

    assert cached(view, entry).status == 'modified'
    assert cached(view, recited) is None
    assert cached(view, missing) is None
    hidden = IndexCitationView(index, ('ws-b',))
    hidden.prefetch((entry, missing))
    assert cached(hidden, entry) is NOT_AVAILABLE
    assert cached(hidden, missing) is NOT_AVAILABLE




class _Embedder:
    def embed(self, texts, *, batch_size):
        return [np.full(DIMENSIONS, 0.25, dtype=np.float32) for _ in texts]


def _build(conn, records, *, now_epoch):
    project_memory_records(
        conn, serving=None, record_batches=[records], embedder=_Embedder(), embed_batch_size=8,
        now_epoch=now_epoch,
    )


def test_a_full_build_caches_what_live_saves_cache(tmp_path, index):
    # A heading cited without a quote, as a memory can still hold one, is judged by its whole section.
    rollback = make_record('The rollback restores a generation.')
    rollback = dataclasses.replace(rollback, citations=[
        citation_entry(source_record=rollback, target=_target(entry=2), now=utc_now())])
    records = [
        _citing('Deploys rebuild first.', (_target(), QUOTE)),
        rollback,
        _citing('Deploys once named a file that is gone.', (_target('docs/gone.md', NOTES + '\nGone.\n'), QUOTE)),
    ]
    dropped = _citing('A memory the store no longer holds.', (_target(), QUOTE))
    _write(index, 'docs/deploy.md')
    for record in (dropped, *records):
        _project(index, record)
    live = _rows(index)

    built_path = tmp_path / 'built.db'
    create_index(built_path)
    with closing(connections.open_db(built_path)) as built:
        _write(built, 'docs/deploy.md')
        _project(built, dropped)
        statements = []
        built.set_trace_callback(statements.append)
        try:
            _build(built, records, now_epoch=12345)
        finally:
            built.set_trace_callback(None)
        prior_reads = [sql for sql in statements if sql.startswith('SELECT ') and 'WHERE memory_id =' in sql
                       and any(f'FROM {table}' in sql for table in ('memory_link_owners', 'citation_statuses'))]
        revision_writes = [sql for sql in statements if sql.startswith('INSERT INTO search_scope_revisions')
                           and "'links:memory'" in sql]
        assert not prior_reads, (len(prior_reads), len(revision_writes), prior_reads)
        assert 1 <= len(revision_writes) <= 3, revision_writes
        _agrees(built)
        rows = _rows(built)
        assert rows == {edge: row for edge, row in live.items() if row['memory_id'] != dropped.id}
        clear_projected_memory_rows(built)
        assert _rows(built) == {}

    index_projection.remove_record(index, dropped.id)
    index.commit()
    assert {row['memory_id'] for row in _rows(index).values()} == {record.id for record in records}


def test_a_failed_rebuild_removes_the_old_cache_and_can_retry(index):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _build(index, [record], now_epoch=100)
    assert _read(index, record.citations[0]).status == 'current'

    def interrupted():
        yield [record]
        raise OSError('interrupted memory input')

    with pytest.raises(OSError, match='interrupted memory input'):
        project_memory_records(
            index, serving=None, record_batches=interrupted(), embedder=_Embedder(), embed_batch_size=8,
            now_epoch=200,
        )
    assert _rows(index) == {}
    assert index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 0
    assert document_input_digest(index, document_id('ws-a', 'docs/deploy.md')) == hashlib.sha256(NOTES.encode()).hexdigest()
    _build(index, [record], now_epoch=300)
    _agrees(index)
    assert _read(index, record.citations[0]).status == 'current'


def _write_deck(conn, line, path='docs/deck.pptx', *, generated=None):
    """A one-slide deck stored as a build stores it, whose last line is a text box its author wrote or, for a shape
    linked to the guide, the line its decoder writes: the two read the same. ``generated`` is a list of decoder
    lines the caller's record claims, which the writer does not take."""
    from daecore.document_extraction.providers import decoder_identity
    from daecore.documents.native.builder import NativeBuilder
    from daecore.documents.native.check import read_native
    from daecore.documents.outline import explicit_text_outline

    builder = NativeBuilder('pptx')
    builder.heading('Slide 1', 1, {'slide': 1}, role='slide')
    builder.block('paragraph', ['Ship the release notes first.'], {'slide': 1})
    if line == 'authored':
        builder.block('paragraph', ['Link: guide.pdf'], {'slide': 1})
    else:
        builder.block('paragraph', ['Link: ', ('link', 'guide.pdf', 'guide.pdf')], {'slide': 1}, role='links')
    digest = hashlib.sha256(line.encode()).digest()
    outline = explicit_text_outline(read_native(builder.finish(), format='pptx', input_digest=digest, stem='deck'))
    claimed = {} if generated is None else {'generated': generated}
    write_document(conn, IndexedDocument(
        workspace_id='ws-a', source_path=path, corpus_state='live', input_sha256=digest.hex(),
        outline=outline, extraction={
            'format': 'pptx', **decoder_identity('pptx'), 'sections': [], 'omissions': [], 'omission_notes': [],
            **claimed},
    ))
    conn.commit()
    return outline, digest


def test_a_saved_quote_reads_stale_once_the_decoder_writes_its_words(index):
    outline, digest = _write_deck(index, 'authored')
    target = CitationTarget(id=document_id('ws-a', 'docs/deck.pptx'), content='', document=DocumentTarget(
        scope='ws-a', path='docs/deck.pptx', outline=outline, input_digest=digest.hex()))
    record = _citing('The deck links the guide.', (target, 'Link: guide.pdf'))
    _project(index, record)
    assert _read(index, record.citations[0]).status == 'current'
    # The text box becomes a shape linked to the guide: the file reads the same, but its author no longer wrote it.
    _write_deck(index, 'decoder')
    assert _read(index, record.citations[0]).status == 'stale'
    _agrees(index)


def test_the_writer_records_the_decoder_lines_and_a_reader_refuses_them_out_of_form(index):
    from daecore.storage.index.document_reads import read_document_by_id
    from daecore.storage.index.errors import SchemaMismatchError

    # The record claims other lines; the writer keeps the outline's, and the stored document reads them back.
    outline, _digest = _write_deck(index, 'decoder', generated=[[0, 1]])
    stored = read_document_by_id(index, document_id('ws-a', 'docs/deck.pptx'), include_text=True)
    assert len(outline.generated) == 2 and stored.extraction['generated'] == [list(line) for line in outline.generated]
    assert stored.outline().generated == outline.generated
    # Damaged lines are an index fault, which a rebuild repairs, never a document with fewer decoder lines.
    for lines in (stored.extraction['generated'][::-1], [[0, len(stored.text) + 1]], [[0.0, 7]], [[3, 3]], {}, None):
        damaged = dataclasses.replace(stored, extraction={**stored.extraction, 'generated': lines})
        with pytest.raises(SchemaMismatchError, match='decoder lines'):
            damaged.outline()
    # A record without its lines is damaged too: the writer always keeps them, none included.
    missing = dataclasses.replace(stored, extraction={key: value for key, value in stored.extraction.items()
                                                      if key != 'generated'})
    with pytest.raises(SchemaMismatchError, match='decoder lines'):
        missing.outline()
    # Lines the decoder wrote need the record that keeps them.
    with pytest.raises(ValueError, match='extraction record'):
        write_document(index, IndexedDocument(workspace_id='ws-a', source_path='docs/bare.pptx', corpus_state='live',
                                              input_sha256=_digest.hex(), outline=outline))


def test_a_moved_native_file_is_found_by_its_text(index):
    outline, digest = _write_deck(index, 'decoder')
    target = CitationTarget(id=document_id('ws-a', 'docs/deck.pptx'), content='', document=DocumentTarget(
        scope='ws-a', path='docs/deck.pptx', outline=outline, input_digest=digest.hex()))
    record = _citing('The deck ships the notes first.', (target, 'Ship the release notes first.'))
    _project(index, record)
    _delete(index, 'docs/deck.pptx')
    _write_deck(index, 'decoder', 'docs/moved.pptx')
    reading = _read(index, record.citations[0])
    assert (reading.status, reading.moved, reading.path) == ('current', True, 'docs/moved.pptx')
    _agrees(index)


@pytest.mark.parametrize('fault', sorted(STATUS_FAULTS))
def test_each_status_fault_is_reported(index, fault):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)
    assert not STATUS_FAULTS & set(document_integrity_faults(index))
    if fault == 'citation status without its memory':
        chunk_projection.delete_memory_chunk(index, record.id)
    elif fault == 'citation status judged against another revision':
        index.execute('UPDATE citation_statuses SET target_revision = randomblob(32)')
    else:
        _write(index, 'docs/copy.md')
        index.execute(
            'UPDATE citation_statuses SET resolved_document_id = ?, target_revision = ?',
            (document_id('ws-a', 'docs/copy.md'), hashlib.sha256(NOTES.encode()).digest()),
        )
    assert STATUS_FAULTS & set(document_integrity_faults(index)) == {fault}
