"""Project memory records into the hybrid retrieval index.

Written and imported memories retrieve through the same dense+lexical stack
as corpus docs: each live record gets one row in the chunks table, keyed by
the record's own typed reference, embedded at write time through the drainer's post-flush
hook — never on the agent's call path. The store stays the source of truth;
the index is a projection, re-derived in full after every corpus rebuild and
incrementally upserted by the outbox hook in steady state.

This retires the lexical zero-overlap gate as the memory recall mechanism: a
semantic match phrased with disjoint vocabulary can now surface through the
dense lane. The lexical scorer remains only as the fallback when the index
carries no memory rows (fresh install, no daemon, isolated test stores).
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from typing import Any

from daecore import storage
from daecore.memory.coordinate_runtime import mirrored_header_length
from daecore.memory.coordinates import Origin, primary_content_type
from daecore.memory.schema import MemoryRecord, validate_content_types
from daecore.storage.schema import (
    PROJECTION_VERSION,
    memory_projection_identity,
)
from daecore.time_utils import format_time, sortable_time

# Increment when canonical memory records project to materially different
# retrieval rows under otherwise identical record and model artifacts.
# Lifecycle fields stay out of the current projection: tier and attention are
# derived store truth, and the index carries no relevance-adjacent state.
PROJECTION_CONTRACT_VERSION = 3
MEMORY_GEOMETRY_VERSION = "memory-record.v1"

def index_content_types(record: MemoryRecord) -> list[str]:
    """Return the record's already-validated current routing facets."""

    return validate_content_types(record.content_types)


def record_to_chunk(record: MemoryRecord) -> dict[str, Any]:
    """Build one current-schema retrieval row for a memory revision.

    The row is a pure function of the record, so a readback can compare a
    stored projection with the canonical record field by field.
    """

    kinds = index_content_types(record)
    posteriors = record.facet_posteriors or None
    primary = primary_content_type(kinds)
    identity = memory_projection_identity(
        memory_id=record.id,
        correction_revision_identity=str(record.correction_revision_identity),
        content=record.content,
    )
    return {
        'qrel_target_id': identity.qrel_target_id,
        'source_uid': identity.source_uid,
        'revision_occurrence_id': identity.revision_occurrence_id,
        'content_revision_id': identity.content_revision_id,
        'content_blob_id': identity.content_blob_id,
        'atom_identity': identity.atom_identity,
        'passage_content_hash': identity.passage_content_hash,
        'projection_version': PROJECTION_VERSION,
        'geometry_version': MEMORY_GEOMETRY_VERSION,
        'memory_id': record.id,
        'correction_revision_identity': record.correction_revision_identity,
        'content': record.content,
        'header_length': mirrored_header_length(record),
        'source': 'memory',
        'source_path': f'memory://{record.id}',
        'section_path': None,
        'title': None,
        'type': 'memory',
        'metadata': None,
        'content_type': primary,
        'content_types': kinds,
        'facet_confidence': record.facet_confidence,
        'facet_posteriors': posteriors,
        'classifier_version': record.classifier_version,
        'tau_version': record.tau_version,
        'workspace_id': record.workspace_id,
        'origin': record.origin.value,
        'origin_subtype': record.origin_subtype,
        'corpus_state': None,
        'corpus_state_reason': None,
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
        'corpus_date': None,
        'updated_at': sortable_time(format_time(record.created_at)),
    }


def project_record(
    conn,
    record: MemoryRecord,
    embedding: list[float],
    *,
    consent: dict | None = None,
) -> int:
    """Upsert one record's index row. Caller owns the transaction/commit.

    Returns 0 when the record is skipped.
    """
    if not record.is_current:
        remove_record(conn, record.id)
        return 0
    from daecore.sync.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record, consent):
        remove_record(conn, record.id)
        return 0
    written = storage.upsert_memory_chunk(
        conn,
        chunk=record_to_chunk(record),
        embedding=embedding,
        now_epoch=int(time.time()),
    )
    if record.origin is Origin.IMPORTED:
        from daecore.memory.mirrored_documents import project_mirrored_record

        project_mirrored_record(conn, record)
    return written


def remove_record(conn, memory_id: str) -> bool:
    """Remove a record's index row (forgotten/expired records)."""
    removed = storage.delete_memory_chunk(conn, memory_id)
    if memory_id.startswith('imp_'):
        from daecore.memory.mirrored_documents import forget_mirrored_record

        forget_mirrored_record(conn, memory_id)
    return removed


def _projection_matches(record: MemoryRecord, row: dict | None, *, dimensions: int) -> bool:
    from daecore.storage.vector_encoding import encoded_vector_size

    if row is None or row['id'] != storage.memory_chunk_id(record.id):
        return False
    vector = row.get('_embedding')
    if vector is None or len(vector) != encoded_vector_size(dimensions):
        return False
    import numpy as np

    if not np.isfinite(storage.unpack_embedding(vector)).all():
        return False
    expected = record_to_chunk(record)
    for field, value in expected.items():
        actual = row.get(field)
        if field in {'metadata', 'facet_posteriors', 'content_types'} and actual is not None:
            try:
                actual = json.loads(actual)
            except (ValueError, TypeError):
                return False
        if actual != value:
            return False
    return True


def converge_projection(
    config, store, *, fence, embed_fn: Callable[[list[str]], Any],
    on_progress: Callable[[int], None] | None = None,
) -> dict:
    """Finish and verify canonical memory projection under a containing fence.

    The existing outbox owns replay and acknowledgement. This explicit update
    pass can retry previously capped work once the environment has changed;
    a stalled or failing obligation stops convergence rather than pretending
    an empty completed-work count means success. Reuse vectors only under
    unchanged embedding identity and content.
    """
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.memory.native_import import consent_state
    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal, OutboxDrainer
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Authority, Effect
    from daecore.retrieval.indexer import _embed_compat_mismatch
    from daecore.storage.index_generations import generation_lease, index_exists
    from daecore.sync.consent import imported_record_is_eligible

    if current_operation_context() is not fence.operation_context:
        raise RuntimeError('projection convergence requires its active containing fence')
    fence.operation_context.require(Authority.CANONICAL_STORE, Effect.MUTATE)
    fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
    records = [] if store is None else store.list_records(include_inactive=True)
    consent = consent_state()
    expected = {record.id: record for record in records if record.is_current and imported_record_is_eligible(record, consent)}
    dimensions = storage.infer_embed_dim(config.embedder_model)
    if not index_exists(config.index_path):
        if expected or (store is not None and store.backend.pending_projection(limit=1)):
            raise RuntimeError('memory projection requires a serving index')
        return {'memory_records': 0, 'completed_obligations': 0, 'vector_sha256': hashlib.sha256(b'').hexdigest()}

    def read_rows():
        with generation_lease(config.index_path):
            conn = storage.open_db_readonly(config.index_path, allow_wal=True)
            try:
                storage.verify_schema(conn, embed_dim=dimensions, embedder_model=config.embedder_model)
                from daecore.storage.lexical import require_coverage

                require_coverage(conn)
                if (
                    storage.get_meta(conn, 'embedder_fingerprint') != embed_model_fingerprint(config.embedder_model)
                    or _embed_compat_mismatch(conn) is not None
                ):
                    raise RuntimeError('memory projection requires a compatible rebuilt index')
                rows = conn.execute(
                    'SELECT chunks.*, chunk_vectors.embedding_ref AS _embedding_ref FROM chunks '
                    'LEFT JOIN chunk_vectors ON chunk_vectors.rowid = chunks.rowid WHERE chunks.memory_id IS NOT NULL'
                ).fetchall()
                from daecore.storage.index_payloads import hydrate_text_rows, payloads

                rows = hydrate_text_rows(conn, rows)
                present = [row for row in rows if row['_embedding_ref'] is not None]
                vectors = payloads(conn).read(row['_embedding_ref'] for row in present)
                for row in rows:
                    row['_embedding'] = None
                for row, vector in zip(present, vectors, strict=True):
                    row['_embedding'] = vector
                for row in rows:
                    row.pop('_embedding_ref')
            finally:
                conn.close()
        indexed = {row['memory_id']: row for row in rows}
        if len(indexed) != len(rows):
            raise RuntimeError('memory projection contains duplicate canonical identities')
        return indexed

    indexed = read_rows()
    if store is None:
        if indexed:
            raise RuntimeError('projected memories exist but their canonical store is absent')
        from daecore.paths import store_presence

        def prove_no_links(_result_ids):
            if store_presence(config)[0] != 'absent':
                raise RuntimeError('canonical store absence was not proven during query withdrawal')

        withdrawals = IndexQueryWithdrawalJournal(config.index_path)
        completed = 0
        while pending := withdrawals.pending():
            for item in pending:
                if not withdrawals.apply(item, prove_no_links):
                    raise RuntimeError('corpus query withdrawal did not converge')
                completed += 1
        return {'memory_records': 0, 'completed_obligations': completed, 'vector_sha256': hashlib.sha256(b'').hexdigest()}
    for record_id, record in expected.items():
        if not _projection_matches(record, indexed.get(record_id), dimensions=dimensions):
            store.backend.enqueue_projection(record_id)
    for record_id in indexed.keys() - expected.keys():
        if store.backend.has_pending_classification(record_id) and store.backend.is_record_held(record_id):
            # A hold excludes the row from the readable population, but is
            # not erasure. Preserve its classification for repair; the drain
            # below reports the hold instead of clearing that durable work.
            continue
        store.backend.enqueue_projection(record_id, 'delete')

    def project(record):
        from daecore.storage.vector_encoding import encoded_vector_size

        prior = indexed.get(record.id)
        vector = None
        if prior is not None and prior['content'] == record.content:
            candidate = prior.get('_embedding')
            if candidate is not None and len(candidate) == encoded_vector_size(dimensions):
                import numpy as np

                if np.isfinite(storage.unpack_embedding(candidate)).all():
                    vector = candidate
        if vector is None:
            vectors = iter(embed_fn([record.content]))
            vector = next(vectors)
            if next(vectors, None) is not None:
                raise RuntimeError('embedder returned more vectors than requested')
        with generation_lease(config.index_path):
            conn = storage.open_db(config.index_path)
            try:
                project_record(conn, record, vector, consent=consent)
                conn.commit()
            finally:
                conn.close()

    def remove(record_id):
        with generation_lease(config.index_path):
            conn = storage.open_db(config.index_path)
            try:
                remove_record(conn, record_id)
                conn.commit()
            finally:
                conn.close()

    from daecore.memory.deferred_classification import classify_obligation

    withdrawals = IndexQueryWithdrawalJournal(config.index_path)
    drainer = OutboxDrainer(
        store.backend, project=project, remove=remove,
        withdrawal_journal=withdrawals, withdraw_results=store.backend.commit_query_result_link_removal,
        classify=lambda item: classify_obligation(store, item),
    )
    completed = 0
    while store.backend.pending_projection(limit=1) or withdrawals.pending(limit=1):
        step = drainer.drain_once(max_attempts=None)
        completed += step
        if on_progress is not None and step:
            try:
                on_progress(completed)
            except Exception:  # noqa: BLE001 - a display error cannot abort recovery
                pass
        if step == 0:
            pending = store.backend.pending_projection(limit=1)
            if pending and pending[0].op == 'classify' and store.backend.is_record_held(pending[0].record_id):
                raise RuntimeError(
                    f'memory projection awaits repair of quarantined memory {pending[0].record_id}; '
                    'run daecore doctor --verbose before retrying the update'
                )
            detail = pending[0].last_error if pending else 'query withdrawal remains pending'
            raise RuntimeError(f'memory projection did not converge: {detail or "no progress"}')
    # Classification can change canonical rows during draining. Read them back
    # independently rather than treating a projector callback's input as proof
    # of the final store. This full scan belongs to offline update verification.
    expected = {
        record.id: record for record in store.list_records(include_inactive=True)
        if record.is_current and imported_record_is_eligible(record, consent)
    }
    observed = read_rows()
    if observed.keys() != expected.keys() or any(
        not _projection_matches(record, observed.get(record_id), dimensions=dimensions)
        for record_id, record in expected.items()
    ):
        raise RuntimeError('memory projection readback differs from the canonical population')
    digest = hashlib.sha256()
    for record_id, row in sorted(observed.items()):
        digest.update(record_id.encode('utf-8') + b'\0' + row['_embedding'])
    return {'memory_records': len(expected), 'completed_obligations': completed, 'vector_sha256': digest.hexdigest()}


__all__ = [
    'converge_projection',
    'index_content_types',
    'project_record',
    'record_to_chunk',
    'remove_record',
]
