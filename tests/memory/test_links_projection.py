"""A change to a memory's citations or notes alone refreshes its links in the index, and nothing else.

The text, its vector and every ranking cache stay as they were, so no model
runs; the record's written links and the statuses of the documents it cites
follow the change, and readers see the links changed.
"""

from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore import storage
from daecore.documents import outline_document
from daecore.memory import index_projection
from daecore.memory.citations import CitationInput, citations_revision_for
from daecore.memory.correction import annotate_record
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.store import MemoryStore
from daecore.storage.documents import IndexedDocument, document_id, links_revision, write_document
from tests._helpers.classification import complete_pending_classification
from tests._helpers.document_targets import document_target
from tests._helpers.memory_links import current_memory_links
from tests._helpers.serving_index import create_index

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-a'
GUIDE = '# Guide\n\nRun the installer twice.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')
DIMENSIONS = storage.infer_embed_dim(storage.EMBED_MODEL)


def _resolve(reference):
    return document_target(reference, GUIDE, scope=WS, path='docs/guide.md') if reference == GUIDE_ID else None


@pytest.fixture
def world(tmp_path):
    store = MemoryStore(tmp_path / 'store', encryption_key=b'L' * 32)
    index = tmp_path / 'index.db'
    create_index(index)
    with closing(storage.open_db(index)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    calls: dict[str, list[str]] = {'project': [], 'links': []}

    def project(record):
        with closing(storage.open_db(index)) as conn:
            index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
            conn.commit()
        calls['project'].append(record.id)

    def refresh(record):
        with closing(storage.open_db(index)) as conn:
            index_projection.project_links(conn, record)
            conn.commit()
        calls['links'].append(record.id)

    drainer = OutboxDrainer(store.backend, project=project, remove=lambda _id: None, project_links=refresh)
    try:
        yield store, index, drainer, calls
    finally:
        store.close()


def _remember(store, content):
    """A new memory whose classification stage has ended, so its publication is queued."""
    record = store.remember(content).record
    complete_pending_classification(store, classifier=None)
    return store.get(record.id)


def _index_state(index, record_id):
    with closing(storage.open_db(index)) as conn:
        row = tuple(conn.execute('SELECT rowid, written_at FROM chunks WHERE memory_id = ?', (record_id,)).fetchone())
        statuses = [tuple(found) for found in conn.execute(
            'SELECT memory_id, status FROM citation_statuses ORDER BY memory_id',
        )]
        return row, statuses, links_revision(conn, (WS,))


def test_a_citation_change_refreshes_the_links_without_projecting_the_text_again(world):
    store, index, drainer, calls = world
    record = _remember(store, 'Installs run twice.')
    drainer.drain_once()
    assert calls == {'project': [record.id], 'links': []}
    row, statuses, revision = _index_state(index, record.id)
    assert statuses == []
    store.update_citations(
        record.id, citations_revision=citations_revision_for(record),
        add=(CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),), corpus_resolver=_resolve,
    )
    assert [item.op for item in store.backend.pending_projection()] == ['links']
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
    annotate_record(store, record.id, content='See [the guide](docs/guide.md).')
    drainer.drain_once()
    current = store.get(record.id)
    with closing(storage.open_db(index)) as conn:
        links = current_memory_links(conn, current)
        revision = links_revision(conn, (WS,))
    assert all(found is not None for found in links.values()) and any(links.values())
    # A citation of another memory has no row of its own in the index.
    store.update_citations(
        record.id, citations_revision=citations_revision_for(current), add=(CitationInput(cited.id),),
    )
    drainer.drain_once()
    assert calls['links'] == [record.id, record.id]
    with closing(storage.open_db(index)) as conn:
        assert links_revision(conn, (WS,)) > revision


def test_a_links_refresh_never_drops_a_queued_publication(world):
    store, _index, _drainer, _calls = world
    record = _remember(store, 'Installs run twice.')
    (queued,) = store.backend.pending_projection()
    assert queued.op == 'upsert'
    # A worker may be publishing the record as it was: a fresh publication follows.
    store.backend.enqueue_projection(record.id, 'links')
    (fresh,) = store.backend.pending_projection()
    assert (fresh.op, fresh.seq > queued.seq) == ('upsert', True)
    store.backend.enqueue_projection(record.id, 'delete')
    (removal,) = store.backend.pending_projection()
    store.backend.enqueue_projection(record.id, 'links')
    assert [(item.op, item.seq) for item in store.backend.pending_projection()] == [('delete', removal.seq)]


def test_a_note_edit_during_refresh_is_pending_until_its_own_refresh(world):
    from daecore.memory.correction import edit_annotation, withdraw_annotation
    from tests._helpers.memory_links import stored_memory_links

    store, index, drainer, calls = world
    record = _remember(store, 'Use [the runbook](ops/runbook.md).')
    drainer.drain_once()

    def ranking_rows():
        with closing(storage.open_db_readonly(index)) as conn:
            return (
                [tuple(row) for row in conn.execute('SELECT * FROM chunks ORDER BY rowid')],
                [tuple(row) for row in conn.execute('SELECT * FROM chunk_vectors ORDER BY rowid')],
                [tuple(row) for row in conn.execute(
                    "SELECT * FROM search_scope_revisions WHERE scope NOT LIKE 'links:%' ORDER BY scope",
                )],
            )

    before = ranking_rows()
    annotate_record(store, record.id, content='See [[Old guide]].')
    (note,) = store.get(record.id).metadata['annotations']
    refresh = drainer.project_links

    def edit_after_read(old_record):
        edit_annotation(store, record.id, annotation_event_id=note['event_id'], annotation_revision=note['revision'],
                        content='See [[New guide]].')
        refresh(old_record)

    drainer.project_links = edit_after_read
    assert drainer.drain_once() == 1
    (queued,) = store.backend.pending_projection()
    assert queued.op == 'links'
    current = store.get(record.id)
    with closing(storage.open_db_readonly(index)) as conn:
        assert current_memory_links(conn, current)[note['event_id']] is None

    drainer.project_links = refresh
    assert drainer.drain_once() == 1
    assert store.backend.pending_projection() == []
    with closing(storage.open_db_readonly(index)) as conn:
        links = current_memory_links(conn, current)
        assert [link.target for link in links['body']] == ['ops/runbook.md']
        assert [link.target for link in links[note['event_id']]] == ['New guide']
    (edited,) = current.metadata['annotations']
    withdraw_annotation(store, record.id, annotation_event_id=edited['event_id'], annotation_revision=edited['revision'])
    assert drainer.drain_once() == 1
    with closing(storage.open_db_readonly(index)) as conn:
        assert set(stored_memory_links(conn, record.id)) == {'body'}
    assert ranking_rows() == before
    assert calls['project'] == [record.id]
    assert calls['links'] == [record.id] * 3
