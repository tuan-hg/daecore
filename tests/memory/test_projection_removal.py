"""Index cleanup must finish without a model, while eligible writes still need one."""
from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace

import pytest

from daecore.inference.model.registry import embed_model_fingerprint
from daecore.memory.consent import NativeConsentError, consent_state
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.index_projection import project_record
from daecore.memory.projection_convergence import converge_projection
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.records.coordinates import Origin
from daecore.memory.store import MemoryStore
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.paths import home
from daecore.server.lifecycle import ServingContext
from daecore.storage.index import connections, metadata, model_policy
from tests._helpers.execution_profile import stamp_active_embedding_execution
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.operation_authority import offline_store_operation
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests._helpers.serving_index import config_for_index, create_index


@pytest.fixture
def projection_state(tmp_path):
    config = config_for_index(tmp_path / 'index.db')
    create_index(config.index_path)
    with closing(connections.open_db(config.index_path)) as conn:
        stamp_active_embedding_execution(conn)
        metadata.set_meta(conn, 'embedder_fingerprint', embed_model_fingerprint(config.embedder_model))
        conn.commit()
    with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
        with closing(MemoryStore(config, encryption_key=b'p' * 32)) as store:
            yield config, store, SimpleNamespace(operation_context=context)


def _unavailable_embedder(calls):
    def embed(texts, **_kwargs):
        calls.append(tuple(texts))
        raise RuntimeError('embedder unavailable')
    return embed


def _pending_record(store, config, kind, projected):
    if kind == 'imported':
        # A valid imported record can outlive its consent while cleanup is pending.
        record = make_record('Imported body awaiting publication.', origin=Origin.IMPORTED)
        commit_test_records(store.database, [record])
    else:
        record = store.remember('Consult [the guide](guide.md) before proceeding.').record
    if projected:
        consent = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
        with closing(connections.open_db(config.index_path)) as conn:
            project_record(conn, record, [0.125] * model_policy.infer_embed_dim(config.embedder_model), consent=consent)
            conn.commit()
            if kind != 'imported':
                assert conn.execute('SELECT COUNT(*) FROM memory_link_owners WHERE memory_id=?',
                                    (record.id,)).fetchone()[0] == 1
    if kind == 'retired':
        # Retiring before publication produces a real retired upsert.
        supersede_record(store, record.id, CorrectionRequest(
            reason='The rule no longer applies.', now=record.created_at + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, record.id),
        ),
        )
        record = store.get(record.id)
        assert not record.is_current
    pending, = store.database.pending_projection()
    assert pending.record_id == record.id and pending.op == 'upsert'
    return record


def _assert_removed(config, store, record):
    assert store.database.pending_projection() == []
    assert store.get(record.id) is not None, 'index cleanup must retain canonical history'
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        for table in ('chunks', 'memory_link_owners'):
            assert conn.execute(f'SELECT COUNT(*) FROM {table} WHERE memory_id=?', (record.id,)).fetchone()[0] == 0


@pytest.mark.parametrize('kind', ['retired', 'imported'])
@pytest.mark.parametrize('projected', [False, True])
def test_convergence_removes_excluded_records_without_embedding(projection_state, kind, projected):
    config, store, fence = projection_state
    record = _pending_record(store, config, kind, projected)
    calls = []
    result = converge_projection(config, store, fence=fence, embed_fn=_unavailable_embedder(calls))
    assert calls == []
    assert result['memory_records'] == 0 and result['completed_obligations'] == 1
    _assert_removed(config, store, record)


def test_convergence_keeps_eligible_work_pending_when_embedding_fails(projection_state):
    config, store, fence = projection_state
    record = _pending_record(store, config, 'eligible', False)
    calls = []
    with pytest.raises(RuntimeError, match='embedder unavailable'):
        converge_projection(config, store, fence=fence, embed_fn=_unavailable_embedder(calls))
    assert calls == [(record.content,)]
    pending, = store.database.pending_projection()
    assert pending.op == 'upsert' and pending.attempts == 1


@pytest.mark.parametrize('kind', ['retired', 'imported', 'eligible'])
def test_daemon_projection_checks_eligibility_before_loading_model(projection_state, monkeypatch, kind):
    config, store, _fence = projection_state
    record = _pending_record(store, config, kind, False)
    calls, model_gets = [], []

    def model_boundary(**_kwargs):
        model_gets.append(True)
        return SimpleNamespace(embed=_unavailable_embedder(calls))

    with ServingContext(config) as serving:
        monkeypatch.setattr(serving, '_get_model', model_boundary)
        drainer = OutboxDrainer(store.database, project=serving._memory_projection.project,
                               remove=serving._memory_projection.remove,
                               project_links=serving._memory_projection.links)
        completed = drainer.drain_once()
        if kind == 'eligible':
            assert completed == 0
            assert model_gets == [True] and calls == [(record.content,)]
            pending, = store.database.pending_projection()
            assert pending.attempts == 1 and 'embedder unavailable' in pending.last_error
        else:
            assert completed == 1
            assert model_gets == [] and calls == []
            _assert_removed(config, store, record)


def test_unreadable_consent_keeps_projection_and_work_pending(projection_state, monkeypatch):
    config, store, _fence = projection_state
    record = _pending_record(store, config, 'imported', True)
    ledger = home() / 'external_imports.json'
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text('{broken', encoding='utf-8')
    with pytest.raises(NativeConsentError, match='are damaged at'):
        consent_state()
    with ServingContext(config) as serving:
        monkeypatch.setattr(serving, '_get_model', lambda: pytest.fail('uncertain consent must stop before inference'))
        drainer = OutboxDrainer(store.database, project=serving._memory_projection.project,
                               remove=serving._memory_projection.remove)
        assert drainer.drain_once() == 0
    pending, = store.database.pending_projection()
    assert pending.attempts == 1 and 'unreadable' in pending.last_error
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert conn.execute('SELECT id FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0] == record.id
