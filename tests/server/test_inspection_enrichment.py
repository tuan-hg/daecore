"""Inspection reads who created a memory in its own snapshot; workspace names are optional enrichment."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.records.authorship import creation_attribution
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.inspection import read_inspection_extras
from daecore.server.reply_views import InspectionExtras
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record

_CREATIONS = [('created', {'client': 'Codex', 'model': None}),
              ('reaffirmed', {'client': 'Note writer', 'model': 'note-model'}),
              ('created', {'client': 'Later event', 'model': 'later-model'})]


@contextmanager
def creator_reader(record):
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE events (record_id TEXT, event_type TEXT, payload TEXT)')
    for kind, creator in _CREATIONS:
        conn.execute('INSERT INTO events VALUES (?, ?, ?)', (record.id, kind, json.dumps({'metadata': creator})))
    conn.commit()
    conn.execute('PRAGMA query_only=ON')
    try:
        yield SimpleNamespace(_connection=lambda: conn, get_record=lambda _id: record)
    finally:
        conn.close()


def test_page_reads_and_inspection_name_the_same_first_creator_and_keep_unknowns():
    record = make_record('creator evidence')
    with creator_reader(record) as reader:
        assert read_creators(reader, [record.id, mem_ref('missing')]) == {record.id: {'client': 'Codex', 'model': None}}
    assert read_creators(None, []) == {}
    with pytest.raises(sqlite3.ProgrammingError):
        read_creators(reader, [record.id])
    events = [MemoryEvent(record.id, MemoryEventType(kind), created_at=datetime(2026, 1, 1, tzinfo=UTC),
                          metadata=creator) for kind, creator in _CREATIONS]
    assert creation_attribution(events) == {'client': 'Codex', 'model': None}
    assert creation_attribution(events[1:2]) is None


@pytest.mark.usefixtures('canonical_store_authority')
def test_an_owned_memory_names_its_creator_from_the_inspection_snapshot(tmp_path):
    from daecore.memory.records.authorship import MemoryAuthor
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path))) as store:
        record = store.remember('creator evidence', author=MemoryAuthor(client='Codex', model='model-a'),
                                now=datetime(2026, 1, 1, tzinfo=UTC)).record
        payload = inspect_evidence(record.id, store=store, options=InspectionOptions(classifier_installed=False))
        with store.database.query_snapshot() as reader:
            expected = read_creators(reader, [record.id])[record.id]
    assert payload['created_by'] == expected == {'client': 'Codex', 'model': 'model-a'}


def test_unknown_origins_keep_their_count_and_linked_origins_share_their_name():
    from daecore.server.scoping import origin_workspace_names

    retained = {'ws-one': 'Atlas', 'ws-two': 'Atlas'}
    old = 'ws-' + 'a' * 26
    other = 'ws-' + 'b' * 26
    assert origin_workspace_names([old, other, old, *retained], retained) == [
        'Atlas', 'Unknown project', 'Unknown project']


def test_workspace_names_need_no_store_and_a_failing_registry_leaves_them_out(monkeypatch):
    from daecore.server import scoping

    monkeypatch.setattr(scoping, 'workspace_names', lambda store=None: {'ws-a': 'alpha', 'ws-b': 'beta'})

    def extras(origins):
        record = {'id': mem_ref(), 'workspace_id': 'ws-b', 'metadata': {'corroboration_origins': origins}}
        return read_inspection_extras({'record': record})

    assert extras(['ws-b', 'ws-a']) == InspectionExtras(workspace='beta', origin_workspaces=('alpha', 'beta'))
    assert extras(['ws-b']) == InspectionExtras(workspace='beta')
    assert read_inspection_extras({'record': {'id': mem_ref()}}) == InspectionExtras()

    def unavailable(store=None):
        raise OSError('registry unavailable')

    monkeypatch.setattr(scoping, 'workspace_names', unavailable)
    assert extras(['ws-b', 'ws-a']) == InspectionExtras()


@pytest.mark.parametrize('basis,expected', [('dated_in_document', 'dated_in_document'),
                                           ('last_committed', 'last_committed'), (None, 'unknown'), ('other', 'unknown')])
def test_passage_date_basis_stays_with_its_captured_snapshot(native_text_searcher, basis, expected):
    from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY
    from daecore.server.reply_views import inspection_view
    from daecore.storage.index import chunk_projection
    from tests._helpers.chunks import make_chunk, project_chunks

    conn = native_text_searcher.conn
    chunk = project_chunks([make_chunk('Captured date basis.', source_path='dated.md', workspace_id='a')])[0]
    chunk.update(corpus_date='2026-01-01', metadata={CORPUS_DATE_BASIS_KEY: basis})
    chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
    conn.commit()
    reference = conn.execute('SELECT id FROM chunks').fetchone()[0]
    payload = inspect_evidence(reference, index_conn=conn, options=InspectionOptions(classifier_installed=False))
    conn.execute('UPDATE chunks SET metadata=?', (json.dumps({CORPUS_DATE_BASIS_KEY: 'last_committed'}),))
    conn.commit()
    # The date facts belong to the captured occurrence; nothing reads the index again for them.
    view = inspection_view({'tool': 'inspect', 'ok': True, 'outcome': 'served', 'duration_ms': 0,
                            'inspection': payload}, include=frozenset(), extras=read_inspection_extras(payload))
    assert (view['recorded_at'], view['time_basis'], view['corpus_date_basis']) == ('2026-01-01', expected, expected)
