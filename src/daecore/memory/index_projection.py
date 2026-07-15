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
    memory_class_for_epistemic,
    primary_content_type,
)
from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import MemoryRecord
from daecore.time_utils import format_time

# Legacy declared labels (`rule`, `design`) fold to their successor facets
# (`constraint`, `mechanism`) at projection so legacy-typed records stay
# reachable through the current facet tools. Shared with the validator
# (single source) so both agree on the acceptable inputs.
_TYPE_FOLD = ROUTING_FOLD_ALIASES

def memory_class_for_record(record: MemoryRecord) -> str:
    """Governance class of a record: imported / derived / written.

    Delegates the epistemic -> governance split to the single source of truth
    (`coordinates.memory_class_for_epistemic`), so the rule lives in one place
    rather than being re-derived here.
    """
    return memory_class_for_epistemic(record.epistemic_class or '').value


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


def record_to_chunk(record: MemoryRecord) -> dict[str, Any]:
    """Build the chunks-table dict for one memory record.

    Authority is set explicitly ('imported' for the imported class,
    'generated' otherwise) — NEVER left NULL, because the corpus epistemic
    bridge treats a NULL authority as canonical and a memory record must not
    inherit canonical rank by omission.
    """
    klass = memory_class_for_record(record)
    kinds = index_content_types(record)
    posteriors = record.facet_posteriors or None
    primary = primary_content_type(kinds)
    facet_confidence = None
    if posteriors:
        facet_confidence = posteriors.get(
            primary, max(posteriors.values(), default=None),
        )
    observed = record.observed_at or record.created_at
    return {
        'memory_id': record.id,
        'content': record.content,
        'source': 'memory',
        'source_path': f'memory://{record.id}',
        'section_path': None,
        'title': record.scope,
        'type': 'memory',
        'metadata': {
            'tier': record.tier.value,
            'state': record.state.value,
            'scope': record.scope,
            'tags': list(record.tags or []),
            'source': record.source,
            'epistemic_class': record.epistemic_class,
            'validation_status': record.validation_status,
        },
        'content_type': primary,
        'content_types': kinds,
        'lifecycle_state': record.lifecycle_state,
        'authority': 'imported' if klass == 'imported' else 'generated',
        'facet_confidence': facet_confidence,
        'action_vector': record.action_vector,
        'facet_posteriors': posteriors,
        'classifier_version': record.classifier_version,
        'tau_version': record.tau_version,
        'memory_class': klass,
        # Origin-workspace tag. Carried onto the chunk row so a record stays
        # identifiable by workspace; the corpus workspace filter exempts memory
        # by `memory_class` (not by NULL workspace_id), so this never narrows
        # cross-workspace memory recall.
        'workspace_id': record.workspace_id,
        'zone': record.zone if record.zone and record.zone != 'unanchored' else None,
        'valid_at': format_time(record.valid_at) if record.valid_at else None,
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
        'corpus_date': format_time(observed)[:10] if observed else None,
    }


def project_record(conn, record: MemoryRecord, embedding: list[float]) -> int:
    """Upsert one record's index row. Caller owns the transaction/commit.

    A scanner-flagged record is never projected — mirroring project_all_records,
    a flagged body must not enter the index on the incremental write path either,
    or an index-backed recall channel could surface it. Clearing the flag and
    reprojecting restores the record. Returns 0 when the record is skipped.
    """
    if (getattr(record, 'metadata', None) or {}).get('scanner_flagged') is True:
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
    embedding_cache: dict[str, list[float]] | None = None,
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
    live = [
        r for r in records
        if r.state not in TERMINAL_STATES
        and (getattr(r, 'metadata', None) or {}).get('scanner_flagged') is not True
    ]
    if not live:
        return 0
    cache = embedding_cache or {}
    miss_records = [r for r in live if r.content not in cache]
    miss_map: dict[str, list[float]] = {}
    if miss_records:
        embeddings = embed_fn([r.content for r in miss_records])
        # strict: a short embed batch must fail loudly here, not mispair
        # vectors against the wrong record contents downstream.
        for r, emb in zip(miss_records, embeddings, strict=True):
            miss_map[r.content] = emb.tolist() if hasattr(emb, 'tolist') else list(emb)
    now_epoch = int(time.time())
    count = 0
    for record in live:
        vec = cache.get(record.content)
        if vec is None:
            vec = miss_map[record.content]
        storage.upsert_memory_chunk(
            conn, chunk=record_to_chunk(record), embedding=vec,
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
    scope: str | None = None,
    local_workspace_ids: tuple[str, ...] | None = None,
    foreign_floor: float | None = None,
):
    """Retrieve memory records through the hybrid index.

    Returns a list of MemorySearchHit (record + score + reasons), or None
    when the index carries no written/imported rows — the caller then falls
    back to the lexical scorer (fresh install / isolated store). Lifecycle
    gating, scope filtering against the LIVE record, and activation stay
    with the caller: the index row may lag the record by one outbox hop, so
    every governance decision reads the store copy.

    ``local_workspace_ids`` + ``foreign_floor`` apply the SAME global-posture
    soft scoping as the corpus axis (operator decision: applies on BOTH axes).
    Memory rows carry their origin workspace_id when stamped, so local-origin
    memory is boosted + floor-exempt and foreign-origin memory must clear the
    foreign floor; unstamped (NULL-origin) memory degrades gracefully to no-boost
    but stays admitted. Both default None -> no scoping (byte-identical to the
    pre-scoping behaviour), which the salience / eval call-sites rely on.
    """
    from daecore.memory.search import MemorySearchHit, _scope_matches

    rowids = searcher._rowids_for_facets(
        None, memory_classes=['written', 'imported'],
    )
    if not rowids:
        return None
    raw = searcher.hybrid_search(
        query,
        query_embedding,
        top_k=max(limit * 4, limit),
        top_n=max(limit * 4, 20),
        dense_threshold=None,
        facet_rowids=rowids,
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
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
            # served generation lags the store (e.g. a content-rekey landed but
            # this generation predates it). Note it so the stranded records are
            # recovered from the store below instead of silently vanishing.
            missed = True
            continue
        if scope is not None and not _scope_matches(record, scope):
            continue
        score = float(row.get('score') or 0.0)
        hits.append(MemorySearchHit(
            record=record,
            score=round(score, 6),
            reasons=[
                f'hybrid={score:.4f}',
                f'tier={record.tier.value}',
                f'confidence={record.confidence:.2f}',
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
        for h in search_memory(store, query, limit=max(limit * 4, limit), scope=scope):
            if h.record.id not in seen:
                hits.append(h)
                seen.add(h.record.id)
    return hits


__all__ = [
    'hybrid_memory_hits',
    'index_content_types',
    'memory_class_for_record',
    'project_all_records',
    'project_record',
    'record_to_chunk',
    'remove_record',
]
