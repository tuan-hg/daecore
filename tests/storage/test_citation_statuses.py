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
    build_note_citation_entry,
    rebind_note_citation_entries,
    record_binding,
)
from daecore.memory.records.contracts import (
    ANNOTATIONS_STALE_KEY,
    annotation_revision,
    memory_event_id,
)
from daecore.memory.records.coordinates import Origin
from daecore.retrieval.build.memory import clear_projected_memory_rows, project_memory_records
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.citation_reading import NOT_AVAILABLE, IndexCitationView
from daecore.storage.index.document_state import document_input_digest, document_integrity_faults
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from daecore.time_utils import utc_now
from tests._helpers.annotations import make_annotation
from tests._helpers.records import make_record
from tests._helpers.serving_index import create_index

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
        input_sha256=hashlib.sha256(data).hexdigest(), outline=None,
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


def _note(content, *cited):
    event_id = memory_event_id()
    return make_annotation(content, event_id=event_id, citations=[
        build_note_citation_entry(
            annotation_event_id=event_id, revision=annotation_revision(event_id), content=content,
            target=target, source_quote=None, target_quote=quote, now=utc_now(),
        )
        for target, quote in cited
    ])


def _project(conn, record):
    index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
    conn.commit()


def _rows(conn, *, history=False):
    return {str(row['edge_id']): dict(row) for row in conn.execute(
        'SELECT * FROM citation_statuses WHERE history = ?', (int(history),),
    )}


def _agrees(conn):
    for history in (False, True):
        _agrees_in_view(conn, history=history)


def _agrees_in_view(conn, *, history):
    """Every cached row is what reading its citation now finds."""
    view = IndexCitationView(conn, None, history=history)
    for edge, row in _rows(conn, history=history).items():
        now = view.read(json.loads(row['locator']), quote=row['quote'])
        heading = tuple(json.loads(row['heading'])) if row['heading'] is not None else None
        span = (row['span_start'], row['span_end']) if row['span_start'] is not None else None
        assert (row['status'], row['resolved_document_id'], heading, span) == (
            now.status, now.document_id, now.heading, now.span,
        ), edge
        revision = bytes(row['target_revision']).hex() if row['target_revision'] is not None else None
        assert revision == (document_input_digest(conn, now.document_id) if now.document_id else None), edge
        assert (row['stale_since'] is not None) == (row['status'] == 'stale'), edge


def _read(conn, entry, visible=None):
    return IndexCitationView(conn, visible).read(
        entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
    )


def test_cached_moves_are_independent_of_hidden_copies_and_match_the_history_view(index, monkeypatch):
    record = _citing('Follow the release instructions.', (_target(), QUOTE))
    _write(index, 'docs/live.md')
    _project(index, record)
    write_document(index, IndexedDocument(
        workspace_id='ws-a', source_path='archive/copy.md', corpus_state='sealed',
        input_sha256=hashlib.sha256(NOTES.encode()).hexdigest(), outline=outline_document(NOTES, markdown=True),
    ))
    index.commit()
    entry = record.citations[0]
    assert index.execute('SELECT count(*) FROM citation_statuses WHERE edge_id=?', (entry['edge_id'],)).fetchone()[0] == 2
    _agrees(index)

    def unexpected_parse(*_args):
        raise AssertionError('a policy-matched cache read reparsed the document')

    monkeypatch.setattr('daecore.storage.index.citation_reading.read_locator', unexpected_parse)
    for history, expected in ((False, 'current'), (True, 'stale')):
        view = IndexCitationView(index, ('ws-a',), history=history)
        view.prefetch([entry])
        reading = view.cached(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'])
        assert reading is not None
        assert reading.status == expected
        assert reading.moved is (not history)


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
    write_citation_statuses(index, record.id, [('body', entry)], now=123, citing_scope=None, roots=roots)
    view = IndexCitationView(index, ('ws-a',), roots=roots)
    assert view.cached(entry['target_binding'], quote=QUOTE, edge_id=entry['edge_id']).status == expected


def test_body_and_active_note_citations_of_documents_are_cached_and_nothing_else(index):
    _write(index, 'docs/deploy.md')
    other = make_record('Another memory the body cites.')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    record = dataclasses.replace(record, citations=[
        *record.citations,
        _cite(record, CitationTarget(id=other.id, content=other.content, binding=record_binding(other)), None),
    ])
    active = _note('Checked against the whole file.', (_target(entry=0), None))
    archived = _note('An earlier reading.', (_target(), QUOTE))
    record = dataclasses.replace(record, metadata={'annotations': [active], ANNOTATIONS_STALE_KEY: [archived]})
    _project(index, record)

    rows = _rows(index)
    assert {edge: (row['owner'], row['status']) for edge, row in rows.items()} == {
        record.citations[0]['edge_id']: ('body', 'current'),
        active['citations'][0]['edge_id']: (active['event_id'], 'current'),
    }
    _agrees(index)


def test_imported_memory_contributes_only_its_notes_citations():
    note = _note('Operator context for this passage.', (_target(), QUOTE))
    imported = make_record('A mirrored passage.', origin=Origin.IMPORTED, metadata={'annotations': [note]})
    assert [(owner, entry['edge_id']) for owner, entry in index_projection.document_citations(imported)] == [
        (note['event_id'], note['citations'][0]['edge_id']),
    ]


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
    "UPDATE citation_statuses SET status = 'stale', stale_since = 1, resolved_document_id = NULL, "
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


def test_stale_since_is_the_first_observation_until_the_citation_recovers(index):
    _write(index, 'docs/deploy.md')
    record = _citing('Deploys rebuild first.', (_target(), QUOTE))
    _project(index, record)

    def since():
        (row,) = _rows(index).values()
        return row['stale_since']

    assert since() is None
    _write(index, 'docs/deploy.md', WORDS_GONE)
    assert since() is not None
    index.execute('UPDATE citation_statuses SET stale_since = 1000')
    index.commit()
    # Judged again while still stale, and the memory projected again: the observation holds.
    _write(index, 'docs/deploy.md', WORDS_GONE + '\nMore words.\n')
    assert since() == 1000
    _project(index, record)
    assert since() == 1000
    _write(index, 'docs/deploy.md')
    assert since() is None


def test_an_edited_note_starts_its_own_observation(index):
    _write(index, 'docs/deploy.md', WORDS_GONE)
    note = _note('Checked against the deploy notes.', (_target(), QUOTE))
    record = dataclasses.replace(make_record('Deploys rebuild first.'), metadata={'annotations': [note]})
    _project(index, record)
    index.execute('UPDATE citation_statuses SET stale_since = 1000')
    index.commit()
    # An edited note is a new version whose citations are new edges.
    revision, content = 'f' * 32, 'Checked again against the deploy notes.'
    edited = {**note, 'content': content, 'revision': revision, 'citations': rebind_note_citation_entries(
        note['citations'], annotation_event_id=note['event_id'], revision=revision, content=content,
    )}
    _project(index, dataclasses.replace(record, metadata={'annotations': [edited]}))
    (row,) = _rows(index).values()
    assert row['edge_id'] == edited['citations'][0]['edge_id'] != note['citations'][0]['edge_id']
    assert row['stale_since'] not in (None, 1000)


class _Embedder:
    def embed(self, texts, *, batch_size, parallel):
        return [np.full(DIMENSIONS, 0.25, dtype=np.float32) for _ in texts]


def _build(conn, records, *, now_epoch):
    project_memory_records(
        conn, serving=None, record_batches=[records], embedder=_Embedder(), embed_batch_size=8,
        now_epoch=now_epoch,
    )


def test_a_full_build_caches_what_live_saves_cache_and_restarts_observations(tmp_path, index):
    records = [
        _citing('Deploys rebuild first.', (_target(), QUOTE)),
        _citing('The rollback restores a generation.', (_target(entry=2), None)),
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
        assert {edge: {**row, 'stale_since': None} for edge, row in rows.items()} == {
            edge: {**row, 'stale_since': None} for edge, row in live.items() if row['memory_id'] != dropped.id
        }
        assert [row['stale_since'] for row in rows.values() if row['status'] == 'stale'] == [12345]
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


def test_the_lasting_stale_count_keeps_first_observations_for_selected_memories(index):
    import json

    from daecore.storage.index.citation_reading import (
        lasting_stale_citations,
        write_citation_statuses,
    )
    from tests._helpers.evidence_ids import imp_ref

    _write(index, 'docs/deploy.md')
    # A file never indexed here, with words of its own: no copy of it moved anywhere.
    gone = _target('docs/gone.md', f'# Gone\n\n{QUOTE}\n')
    holders = {}

    def judge(record, now, scope=None, memory_id=None):
        holders[memory_id or record.id] = scope
        write_citation_statuses(index, memory_id or record.id, [('body', entry) for entry in record.citations],
                                now=now, citing_scope=scope)

    def count(since, sources=()):
        visible = [memory_id for memory_id, scope in holders.items() if scope is None or scope in sources]
        return lasting_stale_citations(index, since=since,
                                      selection=('SELECT value AS id FROM json_each(?)', (json.dumps(visible),)),
                                      admits_scope=lambda _scope: True)

    judge(_citing('Deploys rebuild first.', (gone, QUOTE)), 1_000)
    judge(_citing('Deploys rebuild the index.', (gone, QUOTE)), 5_000)
    judge(_citing('Deploys rebuild.', (_target(), QUOTE)), 1_000)
    judge(_citing('Imported: deploys rebuild.', (gone, QUOTE)), 1_000, 'source-a', imp_ref('source-a'))
    assert count(2_000) == (1, 3)
    assert count(2_000, ('source-a',)) == (2, 4)
    assert count(9_000, ('source-a',)) == (3, 4)
    # A citation that stays stale keeps its first observation when judged again.
    stale = _citing('Deploys wait.', (gone, QUOTE))
    judge(stale, 1_000)
    judge(dataclasses.replace(stale, citations=[*stale.citations, _cite(stale, _target(), QUOTE)]), 8_000)
    assert count(2_000) == (2, 5)


def test_a_citation_into_a_source_the_reader_may_not_see_is_neither_checked_nor_stale(index):
    """A visible owned memory cites a mirrored note file of an import source
    the reader's consent does not admit. Whether that file is present or long
    gone must not change the counts; once the source is admitted again, the
    same citation is checked and its stale observation counts."""
    from daecore.storage.index.citation_reading import (
        lasting_stale_citations,
        write_citation_statuses,
    )
    from tests._helpers.records import source_id_fixture

    source = source_id_fixture('imported:hidden')
    path = 'notes/deploy.md'
    note = CitationTarget(id=document_id(source, path), content='', document=DocumentTarget(
        scope=source, path=path, outline=outline_document(NOTES, markdown=True),
        input_digest=hashlib.sha256(NOTES.encode()).hexdigest(), entry=None,
    ))
    record = _citing('Deploys rebuild first.', (note, QUOTE))

    def counts(*, admitted):
        # Far in the future: every stale observation has aged past the window.
        return lasting_stale_citations(
            index, since=2**62, selection=('SELECT value AS id FROM json_each(?)', (json.dumps([record.id]),)),
            admits_scope=lambda scope: scope != source or admitted,
        )

    write_document(index, IndexedDocument(
        workspace_id=source, source_path=path, corpus_state='live', origin='imported',
        input_sha256=hashlib.sha256(NOTES.encode()).hexdigest(), outline=outline_document(NOTES, markdown=True),
    ))
    write_citation_statuses(index, record.id, [('body', entry) for entry in record.citations],
                            now=1_000, citing_scope=None)
    index.commit()
    present = (counts(admitted=False), counts(admitted=True))
    delete_document(index, source, path)
    index.commit()
    gone = (counts(admitted=False), counts(admitted=True))
    assert present[0] == gone[0] == (0, 0)
    assert (present[1], gone[1]) == ((0, 1), (1, 1))
