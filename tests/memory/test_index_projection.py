"""Canonical memory projection comparison at the convergence boundary."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.inference.model.registry import embed_model_fingerprint
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.projection_convergence import converge_projection
from daecore.memory.records.citations import CitationTarget, DocumentTarget, build_citation_entry
from daecore.memory.store import MemoryStore
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.index import chunk_projection, connections, metadata, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from daecore.time_utils import utc_now
from tests._helpers.execution_profile import stamp_active_embedding_execution
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.operation_authority import offline_store_operation
from tests._helpers.records import make_record
from tests._helpers.serving_index import config_for_index, create_index


def _index(config):
    create_index(config.index_path)
    with closing(connections.open_db(config.index_path)) as conn:
        stamp_active_embedding_execution(conn)
        metadata.set_meta(conn, 'embedder_fingerprint', embed_model_fingerprint(config.embedder_model))
        conn.commit()


def test_selected_projection_probes_each_vector_by_key_and_preserves_missing_rows(tmp_path):
    from daecore.memory.index_projection import project_record
    from daecore.memory.projection_readback import verify_selected_projection

    records = [make_record(f'Projection row {i}') for i in range(3)]
    with closing(connections.open_db(tmp_path / 'index.db')) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        for i, record in enumerate(records):
            project_record(conn, record, [1., float(i), 0.])
        conn.commit()

        statements = []
        conn.set_trace_callback(statements.append)
        try:
            verify_selected_projection(conn, records, dimensions=3, citation_roots={})
        finally:
            conn.set_trace_callback(None)
        sql, = (s for s in statements if ' AS _embedding_ref FROM chunks' in s)
        plan = [r[3] for r in conn.execute('EXPLAIN QUERY PLAN ' + sql)]
        assert not any('MATERIALIZE' in step or step.startswith('SCAN ') and 'json_each' not in step
                       for step in plan), plan
        assert sum(step.startswith('SEARCH ') for step in plan) >= 3, plan

        conn.execute('DELETE FROM chunk_search_atoms WHERE chunk_id=?', (records[0].id,))
        conn.execute('DELETE FROM vec_chunks WHERE rowid=(SELECT atom_id FROM chunk_search_atoms WHERE chunk_id=?)',
                     (records[1].id,))
        rows = {r['memory_id']: r['_embedding_ref'] for r in conn.execute(sql)}
        assert set(rows) == {r.id for r in records}
        assert rows[records[0].id] is None and rows[records[1].id] is None
        assert rows[records[2].id] is not None


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('microsecond', [0, 1])
def test_projection_convergence_clears_obsolete_memory_metadata_without_reembedding(tmp_path, microsecond):
    at = datetime(2026, 1, 1, microsecond=microsecond, tzinfo=UTC)
    record = make_record('The canonical body is the only indexed memory text.', created_at=at, updated_at=at)
    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    vector = [0.125] * model_policy.infer_embed_dim(config.embedder_model)
    with closing(connections.open_db(config.index_path)) as conn:
        chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=vector, now_epoch=1)
        conn.execute('UPDATE chunks SET metadata=? WHERE memory_id=?',
                     (json.dumps({'tags': ['obsolete'], 'annotations': [{'content': 'An obsolete attachment copy.'}]}),
                      record.id))
        conn.commit()

    def unexpected_embedding(_texts):
        raise AssertionError('unchanged content must reuse its verified vector')

    with closing(MemoryStore(config, encryption_key=b'p' * 32)) as store:
        set_exact_record_state(store, [record])
        for obligation in store.database.pending_projection():
            store.database.complete_projection(obligation.seq)
        with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            result = converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                         embed_fn=unexpected_embedding)
            assert result['memory_records'] == 1 and result['completed_obligations'] == 1
            assert converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                       embed_fn=unexpected_embedding)['completed_obligations'] == 0
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        row = conn.execute('SELECT metadata FROM chunks WHERE memory_id=?', (record.id,)).fetchone()
        assert row['metadata'] is None


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('already_indexed', [False, True])
def test_offline_convergence_withdraws_a_quarantined_memory_and_keeps_its_hold(tmp_path, already_indexed):
    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    with closing(MemoryStore(config, encryption_key=b'q' * 32)) as store:
        record = store.remember('An unreadable record awaiting repair.').record
        if already_indexed:
            with closing(connections.open_db(config.index_path)) as index:
                chunk_projection.upsert_memory_chunk(index, chunk=record_to_chunk(record),
                                            embedding=[0.125] * model_policy.infer_embed_dim(config.embedder_model),
                                            now_epoch=1)
                index.commit()
        raw = json.dumps({**record.to_dict(), 'origin': 'broken-origin'})
        with store._locked():
            conn = store.database._connection()
            conn.execute('UPDATE records SET payload=? WHERE id=?', (raw, record.id))
            create_hold(conn, record_id=record.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                        current_runtime_identity='convergence-test')
            conn.commit()
        with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            converge_projection(config, store, fence=SimpleNamespace(operation_context=context),
                                embed_fn=lambda _texts: pytest.fail('held content must not be embedded'))
        # The hold is doctor's to repair; releasing it republishes the memory.
        assert store.database.pending_projection() == []
        assert store.database.is_record_held(record.id)
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0] == 0


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('store_present', [False, True])
@pytest.mark.parametrize('derived', ['links', 'statuses'])
def test_convergence_accounts_for_derived_rows_left_without_a_memory(tmp_path, store_present, derived):
    from daecore.memory.index_projection import project_record
    from tests._helpers.memory_links import stored_memory_links

    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    record = make_record('See [the guide](docs/guide.md).')
    if derived == 'statuses':
        text = '# Guide\n\nFollow these steps.\n'
        record = dataclasses.replace(record, citations=[build_citation_entry(
            source_record=record, target=CitationTarget(
                id=document_id('ws-a', 'docs/guide.md'), content='', document=DocumentTarget(
                    scope='ws-a', path='docs/guide.md', outline=outline_document(text, markdown=True),
                    input_digest=hashlib.sha256(text.encode()).hexdigest(),
                ),
            ), source_quote=None, target_quote='Follow these steps.', now=utc_now(),
        )])
    with closing(connections.open_db(config.index_path)) as conn:
        project_record(conn, record, [0.125] * model_policy.infer_embed_dim(config.embedder_model))
        # Each family must be accounted for even when every other family is gone.
        chunk_projection.delete_memory_chunk(conn, record.id)
        if derived == 'statuses':
            from daecore.storage.index.memory_links import delete_memory_links

            delete_memory_links(conn, record.id)
            assert conn.execute('SELECT COUNT(*) FROM citation_statuses').fetchone()[0] == 1
        else:
            assert stored_memory_links(conn, record.id)
        conn.commit()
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
                with closing(connections.open_db_readonly(config.index_path)) as conn:
                    assert stored_memory_links(conn, record.id) == {}
                    assert conn.execute('SELECT COUNT(*) FROM citation_statuses').fetchone()[0] == 0
                assert converge()['completed_obligations'] == 0
    finally:
        if store is not None:
            store.close()


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('fault', ['missing', 'changed_visibility'])
def test_projection_convergence_restores_citation_views(tmp_path, fault):
    config = config_for_index(tmp_path / 'index.db')
    _index(config)
    text = '# Deploys\n\nRebuild the index before every deploy.\n'
    cited = DocumentTarget(
        scope='ws-a', path='docs/deploy.md', outline=outline_document(text, markdown=True),
        input_digest=hashlib.sha256(text.encode()).hexdigest(),
    )
    with closing(connections.open_db(config.index_path)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id='ws-a', source_path='docs/deploy.md', corpus_state='live',
            input_sha256=cited.input_digest, outline=cited.outline,
        ))
        conn.commit()
    record = make_record('Deploys rebuild the index first.')
    record = dataclasses.replace(record, citations=[build_citation_entry(
        source_record=record,
        target=CitationTarget(id=document_id('ws-a', 'docs/deploy.md'), content='', document=cited),
        source_quote=None, target_quote='Rebuild the index before every deploy.', now=utc_now(),
    )])
    dimensions = model_policy.infer_embed_dim(config.embedder_model)
    with closing(MemoryStore(config, encryption_key=b'r' * 32)) as store:
        set_exact_record_state(store, [record])
        with offline_store_operation(INTERNAL_OPERATION_TYPES['runtime-update']) as context:
            def converge():
                return converge_projection(
                    config, store, fence=SimpleNamespace(operation_context=context),
                    embed_fn=lambda texts: [[0.125] * dimensions for _ in texts],
                )['completed_obligations']

            assert converge() == 1
            assert converge() == 0
            with closing(connections.open_db(config.index_path)) as conn:
                if fault == 'missing':
                    conn.execute('DELETE FROM citation_statuses')
                else:
                    conn.execute("UPDATE citation_statuses SET visibility = json_set(visibility, '$[2]', json('[\"docs\"]'))")
                conn.commit()
            assert converge() == 1
            assert converge() == 0
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert [tuple(row) for row in conn.execute('SELECT edge_id, status FROM citation_statuses')] == [
            (record.citations[0]['edge_id'], 'current'),
        ]
