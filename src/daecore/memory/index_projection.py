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
from typing import Any, Callable

from daecore import storage
from daecore.memory.coordinates import primary_content_type
from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import MemoryRecord, format_time

# `constraint` is a sub-slice of rule, not a distinct routing facet — folded
# at projection so recall_rules covers legacy constraint-typed records.
_TYPE_FOLD = {'constraint': 'rule'}

# Epistemic classes that mark a record as machine-derived (shelf-class).
_DERIVED_EPISTEMIC = frozenset(
    {'derived_synthesis', 'generated_synth', 'advisory_synth'}
)


def memory_class_for_record(record: MemoryRecord) -> str:
    """Governance class of a record: imported / derived / written."""
    ec = record.epistemic_class or ''
    if ec == 'imported':
        return 'imported'
    if ec in _DERIVED_EPISTEMIC:
        return 'derived'
    return 'written'


def index_content_types(record: MemoryRecord) -> list[str]:
    """The record's types normalized for index routing (folded, deduped,
    order-preserving). Never empty — typeless collapses to observation."""
    out: list[str] = []
    for t in record.types or []:
        t = _TYPE_FOLD.get(t, t)
        if t and t not in out:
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
        'zone': record.zone if record.zone and record.zone != 'unanchored' else None,
        'valid_at': format_time(record.valid_at) if record.valid_at else None,
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
        'corpus_date': format_time(observed)[:10] if observed else None,
    }


def project_record(conn, record: MemoryRecord, embedding: list[float]) -> int:
    """Upsert one record's index row. Caller owns the transaction/commit."""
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
) -> int:
    """Project every projectable record — the full re-projection used after
    a corpus rebuild and by reconcile paths. Terminal-state records (already
    dead at the runtime axis) are skipped; lifecycle-terminal records are
    projected and filtered at query time like corpus chunks. Returns the
    row count written. Caller commits.
    """
    live = [r for r in records if r.state not in TERMINAL_STATES]
    if not live:
        return 0
    embeddings = embed_fn([r.content for r in live])
    now_epoch = int(time.time())
    count = 0
    for record, emb in zip(live, embeddings):
        vec = emb.tolist() if hasattr(emb, 'tolist') else list(emb)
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
):
    """Retrieve memory records through the hybrid index.

    Returns a list of MemorySearchHit (record + score + reasons), or None
    when the index carries no written/imported rows — the caller then falls
    back to the lexical scorer (fresh install / isolated store). Lifecycle
    gating, scope filtering against the LIVE record, and activation stay
    with the caller: the index row may lag the record by one outbox hop, so
    every governance decision reads the store copy.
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
    )
    hits = []
    for row in raw:
        memory_id = row.get('memory_id')
        if not memory_id:
            continue
        record = store.get(memory_id)
        if record is None:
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
