"""Project memory records into the hybrid retrieval index.

Written and imported memories retrieve through the same dense+lexical stack
as corpus docs: each live record gets one row in the chunks table (stable id
`mem:<record_id>`), embedded at write time through the drainer's post-flush
hook — never on the agent's call path. The store stays the source of truth;
the index is a projection, re-derived in full after every corpus rebuild and
incrementally upserted by the outbox hook in steady state.

This retires the lexical zero-overlap gate as the memory recall mechanism: a
semantic match phrased with disjoint vocabulary can now surface through the
dense lane. The lexical scorer remains only as the fallback when the index
carries no memory rows (fresh install, no daemon, isolated test stores).
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from daecore import storage
from daecore.memory.coordinates import (
    ROUTING_FACETS,
    ROUTING_FOLD_ALIASES,
    Attention,
    primary_content_type,
)
from daecore.memory.schema import MemoryRecord
from daecore.storage.schema import (
    PROJECTION_VERSION,
    memory_projection_identity,
)
from daecore.time_utils import format_time, utc_now

# Increment when canonical memory records project to materially different
# retrieval rows under otherwise identical record and model artifacts.
PROJECTION_CONTRACT_VERSION = 1

# Legacy declared labels (`rule`, `design`) fold to their successor facets
# (`constraint`, `mechanism`) at projection so legacy-typed records stay
# reachable through the current facet tools. Shared with the validator
# (single source) so both agree on the acceptable inputs.
_TYPE_FOLD = ROUTING_FOLD_ALIASES

def index_content_types(record: MemoryRecord) -> list[str]:
    """The record's types normalized for the index routing column: folded,
    deduped, order-preserving, and CLOSED to ROUTING_FACETS.

    A non-routing declared label (legacy `pattern`/`state`, an agent-coined
    value) is diverted here — it stays on the store record (and its
    `declared_types` provenance) but never enters the index routing column.
    Never empty: a record that routes to nothing collapses to observation."""
    out: list[str] = []
    for t in record.types or []:
        t = _TYPE_FOLD.get(t, t)
        if t in ROUTING_FACETS and t not in out:
            out.append(t)
    return out or ['observation']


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
        'memory_id': record.id,
        'correction_revision_identity': record.correction_revision_identity,
        'content': record.content,
        'source': 'memory',
        'source_path': f'memory://{record.id}',
        'section_path': None,
        'title': None,
        'type': 'memory',
        'metadata': {
            'tier': record.tier.value,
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
        'attention': record.attention.value,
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


def project_record(conn, record: MemoryRecord, embedding: list[float]) -> int:
    """Upsert one record's index row. Caller owns the transaction/commit.

    A scanner-flagged record is never projected — mirroring project_all_records,
    a flagged body must not enter the index on the incremental write path either,
    or an index-backed recall channel could surface it. Clearing the flag and
    reprojecting restores the record. Returns 0 when the record is skipped.
    """
    if (
        not record.is_current
        or (getattr(record, 'metadata', None) or {}).get('scanner_flagged') is True
    ):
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
    projected and filtered at query time like corpus chunks. Scanner-flagged
    records are ALSO skipped -- a flagged body never enters the index, so no
    index-backed recall channel can leak it; clearing the flag and reprojecting
    restores it. Returns the row count written. Caller commits.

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
    live = [
        r for r in records
        if r.is_current
        and (getattr(r, 'metadata', None) or {}).get('scanner_flagged') is not True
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
    oci_config=None,
    include_dormant: bool = False,
):
    """Retrieve memory records through the hybrid index.

    Returns a list of MemorySearchHit (record + score + reasons), or None
    when the index carries no written/imported rows — the caller then falls
    back to the lexical scorer (fresh install / isolated store). Lifecycle
    gating against the LIVE record and activation stay
    with the caller: the index row may lag the record by one outbox hop, so
    every governance decision reads the store copy.

    Store-owned memory is installation-global. Workspace attribution never
    changes candidates, scores, or order on this path — no workspace boost
    or foreign floor is threaded, so the returned order is workspace-
    invariant by construction.

    ``oci_config`` is the caller-supplied path-local ranking config (this
    module cannot import the retrieval layer). The composed memory path
    passes mode='off' so the searcher's default authority/recency policy
    coefficients never perturb memory ranking; left None the searcher would
    silently apply its corpus defaults.
    """
    from daecore.memory.search import MemorySearchHit

    rowids = searcher._rowids_for_memory(include_dormant=include_dormant)
    if not rowids:
        return None
    raw = searcher.hybrid_search(
        query,
        query_embedding,
        top_k=max(limit * 4, limit),
        top_n=max(limit * 4, 20),
        dense_threshold=None,
        facet_rowids=rowids,
        oci_config=oci_config,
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
            reasons=[
                f'hybrid={score:.4f}',
                f'tier={record.tier.value}',
                (
                    f'facet_confidence={record.facet_confidence:.2f}'
                    if record.facet_confidence is not None
                    else 'facet_confidence=null'
                ),
            ],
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
    'index_content_types',
    'project_all_records',
    'project_record',
    'record_to_chunk',
    'remove_record',
]
