"""Optional MCP enrichment uses read snapshots and never changes primary evidence."""
from __future__ import annotations

import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory.evidence_inspection import inspect_evidence
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.inspection import read_inspection_extras
from daecore.server.reply_views import InspectionExtras
from tests._helpers.evidence_ids import corp_ref, imp_ref, mem_ref
from tests._helpers.memory_revisions import observation_fixture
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
def test_memory_enrichment_uses_the_shared_read_and_refuses_changed_evidence(changed):
    record = make_record('creator evidence', created_at=datetime(2026, 1, 1, tzinfo=UTC))
    payload = inspect_evidence(record.id, store=SimpleNamespace(
        observe=lambda _id: observation_fixture(record),
        get=lambda _id: record, subject_events_for_record=lambda _id: [],
        facet_labels=lambda digests, *, contract: {},
        predecessors_of=lambda _id: [],
    ))
    if changed:
        payload['record']['revision_identity'] = 'unrelated-revision'
    before = copy.deepcopy(payload)
    with creator_reader(record) as reader:
        @contextmanager
        def snapshot():
            yield reader

        @contextmanager
        def inspection_store():
            yield SimpleNamespace(backend=SimpleNamespace(query_snapshot=snapshot))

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
    assert len(calls) == 2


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
def test_passage_basis_uses_the_read_only_index_and_shared_dating(monkeypatch, basis, expected):
    from daecore.server.lifecycle import ServingContext
    from daecore.storage.index import connections, generations
    from daecore.storage.index.schema import CORPUS_DATE_BASIS_KEY

    connections_opened = []

    def open_index(path, *, allow_wal):
        assert path == 'isolated-index' and allow_wal is True
        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        conn.execute('CREATE TABLE chunks (id TEXT, corpus_date TEXT, metadata TEXT)')
        conn.execute('INSERT INTO chunks VALUES (?, ?, ?)', (corp_ref(), '2026-01-01', json.dumps({CORPUS_DATE_BASIS_KEY: basis})))
        conn.commit()
        conn.execute('PRAGMA query_only=ON')
        connections_opened.append(conn)
        return conn

    monkeypatch.setattr(connections, 'open_db_readonly', open_index)
    payload = {'occurrence': {'id': corp_ref(), 'corpus_date': '2026-01-01'}}
    monkeypatch.setattr(generations, 'index_exists', lambda path: path == 'isolated-index')
    serving = ServingContext(SimpleNamespace(index_path='isolated-index'))
    before = copy.deepcopy(payload)
    assert read_inspection_extras(payload, serving=serving) == InspectionExtras(corpus_date_basis=expected)
    assert payload == before
    with pytest.raises(sqlite3.ProgrammingError):
        connections_opened[0].execute('SELECT 1')
    payload['occurrence']['corpus_date'] = '2026-02-01'
    assert read_inspection_extras(payload, serving=serving) == InspectionExtras()
    serving.close()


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
        with store.backend.query_snapshot() as reader:
            expected = read_creators(reader, [record.id])[record.id]
        assert extras.creator_client == expected['client']
        assert extras.creator_model == expected['model']
        assert payload == before
    finally:
        store.close()
