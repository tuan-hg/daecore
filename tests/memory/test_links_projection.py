"""A change to a memory's citations or notes alone refreshes its links in the index, and nothing else.

The text, its vector and every ranking cache stay as they were, so no model
runs; the record's written links and the statuses of the documents it cites
follow the change, and readers see the links changed.
"""

from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.records.citations import CitationInput
from daecore.memory.store import MemoryStore
from daecore.storage.index import connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from daecore.storage.index.link_revisions import links_revision
from daecore.storage.index.link_view import IndexLinkView
from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
from tests._helpers.document_targets import document_target
from tests._helpers.memory_links import current_memory_links
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.serving_index import create_index

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-a'
GUIDE = '# Guide\n\nRun the installer twice.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')
DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)


def _resolve(reference):
    return document_target(reference, GUIDE, scope=WS, path='docs/guide.md') if reference == GUIDE_ID else None


@pytest.fixture
def world(tmp_path):
    store = MemoryStore(store_config(tmp_path / 'store'), encryption_key=b'L' * 32)
    index = tmp_path / 'index.db'
    create_index(index)
    with closing(connections.open_db(index)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    calls: dict[str, list[str]] = {'project': [], 'links': []}

    def project(record):
        with closing(connections.open_db(index)) as conn:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
            conn.commit()
        calls['project'].append(record.id)

    def refresh(record):
        with closing(connections.open_db(index)) as conn:
            index_projection.project_links(conn, record)
            conn.commit()
        calls['links'].append(record.id)

    drainer = OutboxDrainer(store.database, project=project, remove=lambda _id: None, project_links=refresh)
    try:
        yield store, index, drainer, calls
    finally:
        store.close()


def _remember(store, content):
    """A new memory, its publication queued."""
    record = store.remember(content).record
    return store.get(record.id)


def _revision(conn):
    """The watermark a reader of the one workspace compares."""
    return links_revision(conn, (WS,), IndexLinkView(conn, (WS,)).visibility)


def _index_state(index, record_id):
    with closing(connections.open_db(index)) as conn:
        row = tuple(conn.execute('SELECT rowid, written_at FROM chunks WHERE memory_id = ?', (record_id,)).fetchone())
        statuses = [tuple(found) for found in conn.execute(
            'SELECT memory_id, status FROM citation_statuses ORDER BY memory_id',
        )]
        return row, statuses, _revision(conn)


def test_a_citation_change_refreshes_the_links_without_projecting_the_text_again(world):
    store, index, drainer, calls = world
    record = _remember(store, 'Installs run twice.')
    drainer.drain_once()
    assert calls == {'project': [record.id], 'links': []}
    row, statuses, revision = _index_state(index, record.id)
    assert statuses == []
    store.update_citations(
        record.id,
        add=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),), corpus_resolver=_resolve,
        memory_revision=store.observe(record.id).memory_revision,
    )
    assert [item.op for item in store.database.pending_projection()] == ['links']
    drainer.drain_once()
    assert calls == {'project': [record.id], 'links': [record.id]}
    after_row, after_statuses, after_revision = _index_state(index, record.id)
    assert after_row == row
    assert after_statuses == [(record.id, 'current')]
    assert after_revision > revision


def test_a_note_brings_its_links_and_a_memory_citation_moves_the_links_revision(world):
    store, index, drainer, calls = world
    cited = _remember(store, 'The installer is idempotent.')
    record = _remember(store, 'Installs run twice.')
    drainer.drain_once()
    annotate_record(store, record.id, content='See [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    drainer.drain_once()
    current = store.get(record.id)
    with closing(connections.open_db(index)) as conn:
        links = current_memory_links(conn, current)
        revision = _revision(conn)
    assert all(found is not None for found in links.values()) and any(links.values())
    # A citation of another memory has no row of its own in the index.
    store.update_citations(
        record.id, add=(CitationInput(cited.id),),
        memory_revision=store.observe(record.id).memory_revision,
    )
    drainer.drain_once()
    assert calls['links'] == [record.id, record.id]
    with closing(connections.open_db(index)) as conn:
        assert _revision(conn) > revision


def test_a_links_refresh_never_drops_a_queued_publication(world):
    store, _index, _drainer, _calls = world
    record = _remember(store, 'Installs run twice.')
    (queued,) = store.database.pending_projection()
    assert queued.op == 'upsert'
    # A worker may be publishing the record as it was: a fresh publication follows.
    store.database.enqueue_projection(record.id, 'links')
    (fresh,) = store.database.pending_projection()
    assert (fresh.op, fresh.seq > queued.seq) == ('upsert', True)
    store.database.enqueue_projection(record.id, 'delete')
    (removal,) = store.database.pending_projection()
    store.database.enqueue_projection(record.id, 'links')
    assert [(item.op, item.seq) for item in store.database.pending_projection()] == [('delete', removal.seq)]


def test_a_note_edit_during_refresh_is_pending_until_its_own_refresh(world):
    from daecore.memory.annotation_writes import edit_annotation, withdraw_annotation
    from tests._helpers.memory_links import stored_memory_links

    store, index, drainer, calls = world
    record = _remember(store, 'Use [the runbook](ops/runbook.md).')
    drainer.drain_once()

    def ranking_rows():
        with closing(connections.open_db_readonly(index)) as conn:
            return (
                [tuple(row) for row in conn.execute('SELECT * FROM chunks ORDER BY rowid')],
                [tuple(row) for row in conn.execute('SELECT * FROM chunk_vectors ORDER BY rowid')],
                [tuple(row) for row in conn.execute(
                    "SELECT * FROM search_scope_revisions WHERE scope NOT LIKE 'links:%' ORDER BY scope",
                )],
            )

    before = ranking_rows()
    annotate_record(store, record.id, content='See [[Old guide]].', expected_revisions=reviewed_revisions(store, record.id))
    (note,) = store.get(record.id).metadata['annotations']
    refresh = drainer.project_links

    def edit_after_read(old_record):
        edit_annotation(store, record.id, note_id=note['note_id'],
                        content='See [[New guide]].',
            expected_revisions=reviewed_revisions(store, record.id),
        )
        refresh(old_record)

    drainer.project_links = edit_after_read
    assert drainer.drain_once() == 1
    (queued,) = store.database.pending_projection()
    assert queued.op == 'links'
    current = store.get(record.id)
    with closing(connections.open_db_readonly(index)) as conn:
        assert current_memory_links(conn, current)[note['note_id']] is None

    drainer.project_links = refresh
    assert drainer.drain_once() == 1
    assert store.database.pending_projection() == []
    with closing(connections.open_db_readonly(index)) as conn:
        links = current_memory_links(conn, current)
        assert [link.target for link in links['body']] == ['ops/runbook.md']
        assert [link.target for link in links[note['note_id']]] == ['New guide']
    (edited,) = current.metadata['annotations']
    withdraw_annotation(store, record.id, note_id=edited['note_id'],
        expected_revisions=reviewed_revisions(store, record.id),
    )
    assert drainer.drain_once() == 1
    with closing(connections.open_db_readonly(index)) as conn:
        assert set(stored_memory_links(conn, record.id)) == {'body'}
    assert ranking_rows() == before
    assert calls['project'] == [record.id]
    assert calls['links'] == [record.id] * 3


def test_canonical_link_revision_follows_committed_links_not_projection_or_labeling(world, monkeypatch):
    store, _index, _drainer, _calls = world
    record = store.remember('The canonical link counter starts with this memory.').record
    before = store.database.links_revision(())
    assert before > 0
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    assert label_owed(store, classifier=classifier) == 1
    assert store.database.links_revision(()) == before
    annotate_record(store, record.id, content='See [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    annotated = store.database.links_revision(())
    assert annotated > before
    store.update_citations(
        record.id, add=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),),
        corpus_resolver=_resolve,
        memory_revision=store.observe(record.id).memory_revision,
    )
    cited = store.database.links_revision(())
    assert cited > annotated
    supersede_record(store, record.id, CorrectionRequest(
        reason='This claim has been withdrawn.', expected_revisions=reviewed_revisions(store, record.id),
    ),
    )
    assert store.database.links_revision(()) > cited


def test_attachment_reads_the_same_delivery_revision_as_the_memory_snapshot(world):
    from daecore.memory.canonical.errors import MemoryQueryChanged

    store, index, _drainer, _calls = world
    record = store.remember('A saved memory in both snapshots.').record
    with store.database.query_snapshot() as reader:
        before = reader.delivery_revision()
        store.record_return(response_id='between', occurrence={'schema_version': 1, 'occurrence_id': 'between',
                            'created_at': '2026-09-01T12:00:00Z'}, links=[{
            'memory_id': record.id, 'kind': 'owned_memory', 'final_rank': 1, 'selection_confident': True,
            'revision_identity': record.correction_revision_identity, 'incarnation_id': record.incarnation_id}])
        with closing(connections.open_db_readonly(index, allow_wal=True)) as conn:
            conn.execute('BEGIN')
            try:
                reader.attach_query_snapshot(conn, include_metadata=True)
                with pytest.raises(MemoryQueryChanged, match='deliveries changed'):
                    reader.attach_query_snapshot(conn, include_metadata=True, delivery_revision=before)
            finally:
                conn.rollback()


def test_a_failed_canonical_write_rolls_back_its_link_revision(world, monkeypatch):
    store, _index, _drainer, _calls = world
    record = store.remember('A failed note must change neither the body nor its links.').record
    before = store.database.links_revision(())
    # Fail when the note's link work is queued, after the real record and
    # counter writes. The transaction must roll them all back; none of those
    # writes is mocked.
    from tests._helpers.sql_faults import fail_after_write

    fault = fail_after_write(monkeypatch, store.database,
        matches=lambda sql, _args: sql.startswith('INSERT INTO projection_outbox'),
        error=RuntimeError('link publication failed'))
    with pytest.raises(RuntimeError, match='link publication failed'):
        annotate_record(store, record.id, content='This note cannot commit: see [[Guide]].',
            expected_revisions=reviewed_revisions(store, record.id),
        )
    assert fault.matches == 1
    assert store.database.links_revision(()) == before
    assert not (store.get(record.id).metadata or {}).get('annotations')


@pytest.mark.parametrize('imported,admitted', [(False, True), (True, True), (True, False)],
                         ids=['owned', 'admitted-import', 'hidden-import'])
def test_link_attachment_refuses_only_visible_annotation_changes(world, imported, admitted):
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    store, index, _drainer, _calls = world
    if imported:
        from types import SimpleNamespace

        from daecore.memory.consent import consent_state
        from daecore.sync.consent import grant_install_sources

        grant_install_sources([SimpleNamespace(
            kind='codex', consent_key='imported:codex', workspace_id=None,
            path=index.parent / 'native-notes', segment_key='', files=(),
        )])
        source = consent_state()['imported:codex']['source_id']
        record = make_record('Local annotation on an imported passage.', origin=Origin.IMPORTED,
                             metadata={'_daecore_source_id': source})
        set_exact_record_state(store, [record])
        scopes = (source,) if admitted else ()
    else:
        record = store.remember('Annotation edits do not invalidate the ranking revision.').record
        scopes = ()
    with store.database.query_snapshot() as reader:
        before = reader.links_revision(scopes)
        annotate_record(store, record.id, content='A note saved between the two read snapshots.',
            expected_revisions=reviewed_revisions(store, record.id),
        )
        assert (store.database.links_revision(scopes) > before) is admitted
        with closing(connections.open_db_readonly(index, allow_wal=True)) as conn:
            conn.execute('BEGIN')
            try:
                if admitted:
                    with pytest.raises(MemoryQueryChanged, match='links changed before query attachment'):
                        reader.attach_query_snapshot(conn, link_scopes=scopes)
                else:
                    reader.attach_query_snapshot(conn, link_scopes=scopes)
                    assert conn.execute('SELECT COUNT(*) FROM canonical_memory.records').fetchone()[0] == 1
            finally:
                conn.rollback()
