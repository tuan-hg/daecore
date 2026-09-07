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
from daecore.memory.coordinates import primary_content_type
from daecore.memory.schema import MemoryRecord, validate_content_types
from daecore.storage.schema import (
    PROJECTION_VERSION,
    memory_projection_identity,
)
from daecore.time_utils import format_time, utc_now

# Increment when canonical memory records project to materially different
# retrieval rows under otherwise identical record and model artifacts.
# Lifecycle fields stay out of the current projection: tier and attention are
# derived store truth, and the index carries no relevance-adjacent state.
PROJECTION_CONTRACT_VERSION = 2
MEMORY_GEOMETRY_VERSION = "memory-record.v1"

def index_content_types(record: MemoryRecord) -> list[str]:
    """Return the record's already-validated current routing facets."""

    return validate_content_types(record.content_types)


def record_to_chunk(
    record: MemoryRecord,
    *,
    served_from: str | None = None,
) -> dict[str, Any]:
    """Build one current-schema retrieval row for a memory revision."""

    kinds = index_content_types(record)
    posteriors = record.facet_posteriors or None
    primary = primary_content_type(kinds)
    observed = record.observed_at or record.created_at
    served = served_from or format_time(utc_now())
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
        'source': 'memory',
        'source_path': f'memory://{record.id}',
        'section_path': None,
        'title': None,
        'type': 'memory',
        'metadata': {
            'tags': list(record.tags or []),
        },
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
        'zone': record.zone if record.zone and record.zone != 'unanchored' else None,
        'valid_at': format_time(record.valid_at) if record.valid_at else None,
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
        'corpus_date': format_time(observed)[:10] if observed else None,
        'source_authored_at': format_time(record.valid_at) if record.valid_at else None,
        'observed_at': format_time(observed),
        'served_from': served,
        'served_to': None,
        'edit_episode_id': None,
        'edit_episode_policy_id': None,
        'edit_episode_last_change_at': None,
        'edit_episode_closed_at': None,
        'edit_episode_close_reason': None,
        'edit_episode_successor_id': None,
        'coverage_state': None,
        'coverage_gap_evidence': None,
        'clock_confidence': None,
        'provisional': 0,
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
    return storage.upsert_memory_chunk(
        conn,
        chunk=record_to_chunk(record),
        embedding=embedding,
        now_epoch=int(time.time()),
    )


def remove_record(conn, memory_id: str) -> bool:
    """Remove a record's index row (forgotten/expired records)."""
    return storage.delete_memory_chunk(conn, memory_id)


def _projection_matches(record: MemoryRecord, row: dict | None, *, dimensions: int) -> bool:
    if row is None or row['id'] != storage.memory_chunk_id(record.id):
        return False
    vector = row.get('_embedding')
    if vector is None or len(vector) != dimensions * 4:
        return False
    import numpy as np

    if not np.isfinite(np.frombuffer(vector, dtype=np.float32)).all():
        return False
    expected = record_to_chunk(record, served_from=row['served_from'])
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


def converge_projection(config, store, *, fence, embed_fn: Callable[[list[str]], Any]) -> dict:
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
                if (
                    storage.get_meta(conn, 'embedder_fingerprint') != embed_model_fingerprint(config.embedder_model)
                    or _embed_compat_mismatch(conn) is not None
                ):
                    raise RuntimeError('memory projection requires a compatible rebuilt index')
                rows = [dict(row) for row in conn.execute(
                    'SELECT chunks.*, vec_chunks.embedding AS _embedding FROM chunks '
                    'LEFT JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid WHERE chunks.memory_id IS NOT NULL'
                )]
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
        store.backend.enqueue_projection(record_id, 'delete')

    def project(record):
        prior = indexed.get(record.id)
        vector = None
        if prior is not None and prior['content'] == record.content:
            candidate = prior.get('_embedding')
            if candidate is not None and len(candidate) == dimensions * 4:
                import numpy as np

                if np.isfinite(np.frombuffer(candidate, dtype=np.float32)).all():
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

    withdrawals = IndexQueryWithdrawalJournal(config.index_path)
    drainer = OutboxDrainer(
        store.backend, project=project, remove=remove, start=False,
        withdrawal_journal=withdrawals, withdraw_results=store.backend.commit_query_result_link_removal,
    )
    completed = 0
    while store.backend.pending_projection(limit=1) or withdrawals.pending(limit=1):
        step = drainer.drain_once(max_attempts=None)
        completed += step
        if step == 0:
            pending = store.backend.pending_projection(limit=1)
            detail = pending[0].last_error if pending else 'query withdrawal remains pending'
            raise RuntimeError(f'memory projection did not converge: {detail or "no progress"}')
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


def project_all_records(
    conn,
    records: list[MemoryRecord],
    embed_fn: Callable[[list[str]], Any],
    *,
    embedding_cache: dict[str, bytes | list[float]] | None = None,
) -> int:
    """Project every projectable record — the full re-projection used after
    a corpus rebuild and by reconcile paths. Terminal-state records (already
    dead at the runtime axis) are skipped; lifecycle-terminal records are
    projected and filtered at query time like corpus chunks. Returns the row
    count written. Caller commits.

    `embedding_cache` maps raw record content -> a prior embedding (from the
    pre-rebuild index). A record whose content is in the cache reuses that
    vector and is NOT re-embedded; only genuine cache misses reach `embed_fn`.
    The key is the raw content, so two records with identical text share one
    vector (identical text always embeds identically) and a content edit is a
    cache miss by construction. When every record hits, `embed_fn` is never
    called — the caller can keep the embedder load lazy and skip it entirely.
    The cache is the caller's to invalidate on an embedder-model change (it
    passes an empty map then), mirroring the corpus embedding cache.
    """
    served_from = format_time(utc_now())
    from daecore.memory.coordinates import Origin
    from daecore.memory.native_import import consent_state
    from daecore.sync.consent import imported_record_is_eligible

    consent = (
        consent_state()
        if any(record.origin is Origin.IMPORTED for record in records)
        else {}
    )
    live = [
        record
        for record in records
        if record.is_current and imported_record_is_eligible(record, consent)
    ]
    if not live:
        return 0
    cache = embedding_cache or {}
    miss_records = [r for r in live if r.content not in cache]
    miss_map: dict[str, bytes] = {}
    if miss_records:
        embeddings = embed_fn([r.content for r in miss_records])
        # strict: a short embed batch must fail loudly here, not mispair
        # vectors against the wrong record contents downstream.
        for r, emb in zip(miss_records, embeddings, strict=True):
            miss_map[r.content] = storage.pack_float32(emb)
    now_epoch = int(time.time())
    count = 0
    for record in live:
        vec = cache.get(record.content)
        if vec is None:
            vec = miss_map[record.content]
        storage.upsert_memory_chunk(
            conn, chunk=record_to_chunk(record, served_from=served_from), embedding=vec,
            now_epoch=now_epoch,
        )
        count += 1
    return count


def hybrid_memory_hits(
    searcher,
    store,
    query: str,
    query_embedding,
    *,
    limit: int,
):
    """Retrieve memory records through the hybrid index.

    Returns a list of MemorySearchHit (record + score + reasons), or None
    when the index carries no written/imported rows — the caller then falls
    back to the lexical scorer (fresh install / isolated store). Lifecycle
    gating against the LIVE record stays
    with the caller: the index row may lag the record by one outbox hop, so
    every governance decision reads the store copy.

    Store-owned memory is installation-global. Workspace attribution never
    changes candidates, scores, or order on this path — no workspace boost
    or foreign floor is threaded, so the returned order is workspace-
    invariant by construction. The carried order is the retrieval stack's
    own query/content relevance; lifecycle metadata rides along as labels
    only, and reactive membership is lossless across attention states.
    """
    from daecore.memory.search import MemorySearchHit

    rowids = searcher._rowids_for_memory()
    if not rowids:
        return None
    raw = searcher.hybrid_search(
        query,
        query_embedding,
        top_k=max(limit * 4, limit),
        top_n=max(limit * 4, 20),
        dense_threshold=None,
        facet_rowids=rowids,
    )
    hits = []
    seen: set[str] = set()
    missed = False
    for row in raw:
        memory_id = row.get('memory_id')
        if not memory_id:
            continue
        record = store.get(memory_id)
        if record is None:
            # This index row references an id absent from the live store: the
            # served generation lags the store. Note it so the stranded records are
            # recovered from the store below instead of silently vanishing.
            missed = True
            continue
        score = float(row.get('score') or 0.0)
        hits.append(MemorySearchHit(
            record=record,
            score=round(score, 6),
            reasons=[f'hybrid={score:.4f}'],
        ))
        seen.add(record.id)
    if missed:
        # One or more served rows failed to hydrate. Union in a lexical scan over
        # the live store, keyed on the content-only id both paths share, so a
        # record stranded off this generation is still recalled. Clean records
        # dedup against the hybrid hits (identical id); only the stranded subset is
        # net-new. Fires only during index lag — transient and operator-visible via
        # `daecore doctor` / the next refresh — never on a genuinely empty match.
        from daecore.memory.search import search_memory
        for h in search_memory(store, query, limit=max(limit * 4, limit)):
            if h.record.id not in seen:
                hits.append(h)
                seen.add(h.record.id)
    return hits


__all__ = [
    'hybrid_memory_hits',
    'converge_projection',
    'index_content_types',
    'project_all_records',
    'project_record',
    'record_to_chunk',
    'remove_record',
]
