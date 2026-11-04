"""Optional MCP enrichment uses read snapshots and never changes primary evidence."""
from __future__ import annotations

import copy
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.inspection import read_inspection_extras
from daecore.server.reply_views import InspectionExtras
from tests._helpers.evidence_ids import corp_ref, imp_ref, mem_ref
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record


@contextmanager
def creator_reader(record):
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE events (record_id TEXT, event_type TEXT, payload TEXT)')
    for kind, creator in [('created', {'client': 'Codex', 'model': None}),
                          ('annotated', {'client': 'Note writer', 'model': 'note-model'}),
                          ('created', {'client': 'Later event', 'model': 'later-model'})]:
        conn.execute('INSERT INTO events VALUES (?, ?, ?)', (record.id, kind, json.dumps({'metadata': creator})))
    conn.commit()
    conn.execute('PRAGMA query_only=ON')
    try:
        yield SimpleNamespace(_connection=lambda: conn, get_record=lambda _id: record)
    finally:
        conn.close()


def test_shared_creator_read_selects_first_creation_and_preserves_unknown():
    record = make_record('creator evidence')
    with creator_reader(record) as reader:
        assert read_creators(reader, [record.id, mem_ref('missing')]) == {record.id: {'client': 'Codex', 'model': None}}
    assert read_creators(None, []) == {}
    with pytest.raises(sqlite3.ProgrammingError):
        read_creators(reader, [record.id])


@pytest.mark.parametrize('changed', [False, True])
@pytest.mark.usefixtures('canonical_store_authority')
def test_memory_enrichment_uses_the_shared_read_and_refuses_changed_evidence(changed, tmp_path):
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path))) as store:
        record = store.remember('creator evidence', now=datetime(2026, 1, 1, tzinfo=UTC)).record
        payload = inspect_evidence(record.id, store=store, options=InspectionOptions(classifier_installed=False))
    if changed:
        payload['record']['revision_identity'] = 'unrelated-revision'
    before = copy.deepcopy(payload)
    with creator_reader(record) as reader:
        @contextmanager
        def snapshot():
            yield reader

        @contextmanager
        def inspection_store():
            yield SimpleNamespace(database=SimpleNamespace(query_snapshot=snapshot))

        result = read_inspection_extras(payload, serving=SimpleNamespace(inspection_store=inspection_store))
        assert result == (InspectionExtras() if changed else InspectionExtras(creator_client='Codex'))
    assert payload == before


def test_optional_enrichment_failures_and_imports_need_no_success_fallback():
    calls = []

    def unavailable():
        calls.append(True)
        raise OSError('reader unavailable')

    serving = SimpleNamespace(inspection_store=unavailable, inspection_index=unavailable)
    assert read_inspection_extras({'record': {'id': imp_ref()}}, serving=serving) == InspectionExtras()
    assert calls == []
    for payload in ({'record': {'id': mem_ref()}},
                    {'occurrence': {'id': corp_ref(), 'corpus_date': '2026-01-01'}}):
        assert read_inspection_extras(payload, serving=serving) == InspectionExtras()
    # Passage dates already belong to the captured occurrence, so only memory
    # creator enrichment attempts an optional read here.
    assert len(calls) == 1


def test_a_memory_saved_from_several_workspaces_names_them_even_when_other_reads_fail(monkeypatch):
    from daecore.server import scoping

    def unavailable():
        raise OSError('reader unavailable')

    monkeypatch.setattr(scoping, 'workspace_names', lambda: {'ws-a': 'alpha', 'ws-b': 'beta'})
    serving = SimpleNamespace(inspection_store=unavailable)

    def extras(origins):
        record = {'id': mem_ref(), 'workspace_id': 'ws-b', 'metadata': {'corroboration_origins': origins}}
        return read_inspection_extras({'record': record}, serving=serving)

    assert extras(['ws-b', 'ws-a']) == InspectionExtras(workspace='beta', origin_workspaces=('alpha', 'beta'))
    assert extras(['ws-b']) == InspectionExtras(workspace='beta')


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
    reopened = []

    def unexpected_read():
        reopened.append(True)
        raise AssertionError('date facts must not reopen the index')

    extras = read_inspection_extras(payload, serving=SimpleNamespace(inspection_index=unexpected_read))
    view = inspection_view({'tool': 'inspect', 'ok': True, 'outcome': 'served', 'duration_ms': 0,
                            'inspection': payload}, include=frozenset(), extras=extras)
    assert (view['recorded_at'], view['time_basis'], view['corpus_date_basis']) == ('2026-01-01', expected, expected)
    assert not reopened


def test_real_store_enrichment_preserves_the_shared_inspection(tmp_path, canonical_store_authority):
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.store import MemoryStore

    store = MemoryStore(SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory'))
    try:
        record = store.remember('A memory inspected by both clients.').record
        payload = inspect_evidence(record.id, store=store)
        before = copy.deepcopy(payload)

        @contextmanager
        def inspection_store():
            yield store

        extras = read_inspection_extras(payload, serving=SimpleNamespace(inspection_store=inspection_store))
        with store.database.query_snapshot() as reader:
            expected = read_creators(reader, [record.id])[record.id]
        assert extras.creator_client == expected['client']
        assert extras.creator_model == expected['model']
        assert payload == before
    finally:
        store.close()
