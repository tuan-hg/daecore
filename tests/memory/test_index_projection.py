"""Canonical memory projection comparison at the convergence boundary."""
from __future__ import annotations

import json
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.inference.model.registry import embed_model_fingerprint
from daecore.memory.index_projection import converge_projection, record_to_chunk
from daecore.memory.record_holds import PayloadFailure, create_hold
from daecore.memory.store import MemoryStore
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from tests._helpers.execution_profile import stamp_active_embedding_execution
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.operation_authority import offline_store_operation
from tests._helpers.records import make_record
from tests._helpers.serving_index import config_for_index, create_index


def _index(config):
    create_index(config.index_path)
    with closing(storage.open_db(config.index_path)) as conn:
        stamp_active_embedding_execution(conn)
        storage.set_meta(conn, 'embedder_fingerprint', embed_model_fingerprint(config.embedder_model))
        conn.commit()


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('microsecond', [0, 1])
def test_projection_convergence_clears_obsolete_memory_metadata_without_reembedding(tmp_path, microsecond):
    at = datetime(2026, 1, 1, microsecond=microsecond, tzinfo=UTC)
    record = make_record('The canonical body is the only indexed memory text.', created_at=at, updated_at=at)
    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    vector = [0.125] * storage.infer_embed_dim(config.embedder_model)
    with closing(storage.open_db(config.index_path)) as conn:
        storage.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=vector, now_epoch=1)
        conn.execute('UPDATE chunks SET metadata=? WHERE memory_id=?',
                     (json.dumps({'tags': ['obsolete'], 'annotations': [{'content': 'An obsolete attachment copy.'}]}),
                      record.id))
        conn.commit()

    def unexpected_embedding(_texts):
        raise AssertionError('unchanged content must reuse its verified vector')

    with closing(MemoryStore(config, encryption_key=b'p' * 32)) as store:
        set_exact_record_state(store, [record])
        for obligation in store.backend.pending_projection():
            store.backend.complete_projection(obligation.seq)
        with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            result = converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                         embed_fn=unexpected_embedding)
            assert result['memory_records'] == 1 and result['completed_obligations'] == 1
            assert converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                       embed_fn=unexpected_embedding)['completed_obligations'] == 0
    with closing(storage.open_db_readonly(config.index_path)) as conn:
        row = conn.execute('SELECT metadata FROM chunks WHERE memory_id=?', (record.id,)).fetchone()
        assert row['metadata'] is None


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('already_indexed', [False, True])
def test_offline_convergence_names_the_quarantine_that_keeps_classification_pending(tmp_path, already_indexed):
    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    with closing(MemoryStore(config, encryption_key=b'q' * 32)) as store:
        record = store.remember('An unreadable record awaiting repair.').record
        if already_indexed:
            with closing(storage.open_db(config.index_path)) as index:
                storage.upsert_memory_chunk(index, chunk=record_to_chunk(record),
                                            embedding=[0.125] * storage.infer_embed_dim(config.embedder_model),
                                            now_epoch=1)
                index.commit()
        raw = json.dumps({**record.to_dict(), 'origin': 'broken-origin'})
        with store._locked():
            conn = store.backend._connection()
            conn.execute('UPDATE records SET payload=? WHERE id=?', (raw, record.id))
            create_hold(conn, record_id=record.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                        current_runtime_identity='convergence-test')
            conn.commit()
        with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            with pytest.raises(RuntimeError, match='quarantined memory.*doctor'):
                converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                    embed_fn=lambda _texts: pytest.fail('held content must not be embedded'))
        (stage,) = store.backend.pending_projection()
        assert (stage.record_id, stage.op, stage.attempts) == (record.id, 'classify', 0)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('store_present', [False, True])
def test_convergence_accounts_for_links_left_without_a_memory_row(tmp_path, store_present):
    from daecore.memory.index_projection import project_record
    from tests._helpers.memory_links import stored_memory_links

    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    record = make_record('See [the guide](docs/guide.md).')
    with closing(storage.open_db(config.index_path)) as conn:
        project_record(conn, record, [0.125] * storage.infer_embed_dim(config.embedder_model))
        # A damaged derived index has lost its memory row but still holds links.
        storage.delete_memory_chunk(conn, record.id)
        conn.commit()
        assert stored_memory_links(conn, record.id)
    store = MemoryStore(config, encryption_key=b'o' * 32) if store_present else None
    try:
        with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            def converge():
                return converge_projection(
                    config, store, fence=SimpleNamespace(operation_context=context),
                    embed_fn=lambda _texts: pytest.fail('orphan cleanup must not embed'),
                )

            if not store_present:
                with pytest.raises(RuntimeError, match='canonical store is absent'):
                    converge()
            else:
                assert converge()['completed_obligations'] == 1
                with closing(storage.open_db_readonly(config.index_path)) as conn:
                    assert stored_memory_links(conn, record.id) == {}
                assert converge()['completed_obligations'] == 0
    finally:
        if store is not None:
            store.close()
