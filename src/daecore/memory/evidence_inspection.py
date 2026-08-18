"""One bounded, read-only evidence-inspection core serving both lanes.

``inspect_evidence(reference)`` resolves an exact recall reference — a
store-owned memory id or a current corpus chunk id — and returns the retained
evidence behind it. Owned memory exposes exact revision lineage, classifier
posteriors, tier/attention derivation, and the revision-scoped events it
earned. Corpus and mirrored-source references expose only the exact current
occurrence plus its current surrounding source context; Daecore keeps no
corpus revision chain, and a reference the serving index no longer carries
fails explicitly as stale — similar text is never silently substituted.

Inspection is strictly read-only: it records no delivery, use, attention
credit, tier evidence, or query occurrence. The MCP tool and the operator CLI
share this one core.
"""
from __future__ import annotations

from typing import Any

from daecore.memory.coordinates import governance as _governance
from daecore.memory.coordinates import standing as _standing
from daecore.memory.correction import (
    ANNOTATIONS_KEY,
    AUTHORS_KEY,
    SAC_CORRECTION_PROVENANCE_KEY,
    SAC_MERGE_MARKER,
    SAC_REPLACEMENT_MARKER,
)
from daecore.memory.schema import MemoryRecord
from daecore.storage import decode_content_types, decode_posteriors
from daecore.time_utils import format_time

INSPECTION_SCHEMA_VERSION = 2

_EVENTS_LIMIT_MAX = 200
_SIBLING_LIMIT = 8
_CONTEXT_EXCERPT_CHARS = 400
_PARENT_EXCERPT_CHARS = 1200
_EDGES_LIMIT = 32
_CHAIN_DEPTH_MAX = 256
_PREDECESSOR_LIMIT = 32


class StaleEvidenceReference(LookupError):
    """The reference resolves to no current record or serving occurrence.

    A recall handed out this reference against an earlier state: the source
    was edited, re-chunked, or removed since. Run recall again for a current
    reference — inspection never retargets to similar text.
    """


def _time(value) -> str | None:
    return format_time(value) if value is not None else None


def _excerpt(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[:limit]


def _record_payload(record: MemoryRecord) -> dict[str, Any]:
    """Exact per-revision record evidence, typed by axis."""
    return {
        'memory_id': record.id,
        'revision_identity': record.correction_revision_identity,
        'current': record.is_current,
        'content': record.content,
        'tier': record.tier.value,
        'tier_pinned': record.tier_pinned,
        'tier_derivation': record.tier_derivation,
        'attention': record.attention.value,
        'strength': record.strength,
        'base_half_life_hours': record.base_half_life_hours,
        'origin': record.origin.value,
        'origin_subtype': record.origin_subtype,
        'standing': _standing(record.origin, record.origin_subtype).value,
        'governance': _governance(record.origin).value,
        'workspace_id': record.workspace_id,
        'zone': record.zone,
        'content_types': list(record.content_types),
        'content_type': record.content_type,
        'facet_posteriors': dict(record.facet_posteriors) if record.facet_posteriors else None,
        'facet_confidence': record.facet_confidence,
        'classifier_version': record.classifier_version,
        'tau_version': record.tau_version,
        'declared_types': list(record.declared_types) if record.declared_types else None,
        'created_at': _time(record.created_at),
        'updated_at': _time(record.updated_at),
        'last_activated_at': _time(record.last_activated_at),
        'valid_at': _time(record.valid_at),
        'invalid_at': _time(record.invalid_at),
        'observed_at': _time(record.observed_at),
        'superseded_at': _time(record.superseded_at),
        'recall_count': record.recall_count,
        'activation_count': record.activation_count,
        'successful_use_count': record.successful_use_count,
        'validated_use_count': record.validated_use_count,
        'conflict_count': record.conflict_count,
        'corroboration_count': record.corroboration_count,
        'distinct_recall_queries': list(record.distinct_recall_queries),
        'tags': list(record.tags),
        'linked_memory_ids': list(record.linked_memory_ids),
        'evidence_refs': dict(record.evidence),
        'metadata': dict(record.metadata),
    }


def _chain_head(store, record: MemoryRecord) -> str:
    """Follow ``superseded_by`` forward to the current chain head id."""
    seen = {record.id}
    cur = record
    for _ in range(_CHAIN_DEPTH_MAX):
        next_id = cur.superseded_by
        if not next_id or next_id in seen:
            return cur.id
        nxt = store.get(next_id)
        if nxt is None:
            return cur.id
        seen.add(next_id)
        cur = nxt
    return cur.id


def _lineage_payload(
    store, record: MemoryRecord, priors: list[MemoryRecord],
) -> dict[str, Any]:
    """Typed correction lineage for one owned revision.

    ``priors`` is read once by the caller and shared with the body expansion,
    so a single inspection never queries the supersession edge twice.
    """
    metadata = record.metadata or {}
    predecessors = [
        {
            'memory_id': prior.id,
            'revision_identity': prior.correction_revision_identity,
            'superseded_at': _time(prior.superseded_at),
        }
        for prior in priors[:_PREDECESSOR_LIMIT]
    ]
    return {
        'chain_head': _chain_head(store, record),
        'superseded_by': record.superseded_by,
        'predecessors': predecessors,
        'predecessors_total': len(priors),
        'replacement_of': metadata.get(SAC_REPLACEMENT_MARKER),
        'merge_of': list(metadata.get(SAC_MERGE_MARKER) or []),
        'correction': metadata.get(SAC_CORRECTION_PROVENANCE_KEY),
        'annotations': list(metadata.get(ANNOTATIONS_KEY) or []),
        'authors': list(metadata.get(AUTHORS_KEY) or []),
    }


def _events_payload(
    store, memory_id: str, *, limit: int, offset: int,
) -> dict[str, Any]:
    """Retained events naming this revision, paginated.

    Two kinds, counted separately so neither inflates the other: events whose
    subject IS this revision, and events owned by another record that list it
    as a coactivated peer. The store read is index-served on the subject half;
    the coactivation half rides inside the payload, so the membership test is
    re-applied here rather than trusted from the SQL prefilter.
    """
    limit = max(1, min(int(limit), _EVENTS_LIMIT_MAX))
    offset = max(0, int(offset))
    rows = [
        event for event in store.events_for_record(memory_id)
        if event.record_id == memory_id or memory_id in event.coactivated_ids
    ]
    rows.sort(key=lambda event: (event.created_at, event.event_type.value))
    return {
        'total': len(rows),
        'own_total': sum(1 for event in rows if event.record_id == memory_id),
        'offset': offset,
        'limit': limit,
        'rows': [event.to_dict() for event in rows[offset:offset + limit]],
    }


def _edges_payload(store, memory_id: str) -> list[dict[str, Any]]:
    edges = list(store.edges_for_record(memory_id))
    edges.sort(key=lambda edge: edge.id)
    return [edge.to_dict() for edge in edges[:_EDGES_LIMIT]]


def _inspect_store_record(
    store,
    record: MemoryRecord,
    *,
    include_bodies: bool,
    events_limit: int,
    events_offset: int,
) -> dict[str, Any]:
    owned = _governance(record.origin).value == 'owned'
    payload: dict[str, Any] = {
        'schema_version': INSPECTION_SCHEMA_VERSION,
        'kind': 'evidence_inspection',
        'reference': record.id,
        'lane': 'owned_memory' if owned else 'mirrored_memory',
        'record': _record_payload(record),
        'events': _events_payload(
            store, record.id, limit=events_limit, offset=events_offset,
        ),
        'edges': _edges_payload(store, record.id),
    }
    if owned:
        priors = sorted(store.predecessors_of(record.id), key=lambda r: r.id)
        payload['lineage'] = _lineage_payload(store, record, priors)
        if include_bodies:
            # Bodies stay EXACT — this opt-in exists for correction and audit
            # diffing, which truncation would defeat. The payload is bounded by
            # COUNT instead (_PREDECESSOR_LIMIT), which caps a wide merge
            # winner without corrupting the evidence it was asked for.
            bodies: dict[str, str] = {}
            for prior in priors[:_PREDECESSOR_LIMIT]:
                bodies[prior.id] = prior.content
            successor_id = record.superseded_by
            if successor_id:
                successor = store.get(successor_id)
                if successor is not None:
                    bodies[successor.id] = successor.content
            payload['expanded_bodies'] = dict(sorted(bodies.items()))
    else:
        # Mirrored records (imported): the external source owns any history.
        # Owned annotations survive on the record itself; no Daecore revision
        # chain exists or is fabricated.
        payload['lineage'] = None
        payload['lineage_note'] = (
            'mirrored record — the external source owns content history; '
            'owned annotations, if any, appear on the record metadata'
        )
    return payload


def _chunk_row(index_conn, chunk_id: str):
    try:
        return index_conn.execute(
            'SELECT rowid, * FROM chunks WHERE id = ?', (chunk_id,),
        ).fetchone()
    except Exception:  # noqa: BLE001 — a missing table/column reads as absent
        return None


def _row_get(row, key):
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def _corpus_context(index_conn, row) -> dict[str, Any]:
    """Current surrounding source context for one exact occurrence."""
    context: dict[str, Any] = {'parent_excerpt': None, 'siblings': []}
    parent_id = _row_get(row, 'parent_id')
    chunk_id = str(row['id'])
    if parent_id and str(parent_id) != chunk_id:
        try:
            parent = index_conn.execute(
                'SELECT content FROM chunk_parents WHERE id = ?',
                (str(parent_id),),
            ).fetchone()
        except Exception:  # noqa: BLE001 — retained parents are optional
            parent = None
        if parent is not None:
            context['parent_excerpt'] = _excerpt(
                parent['content'], _PARENT_EXCERPT_CHARS,
            )
        # Surrounding, not leading: order by distance from THIS occurrence's
        # ordinal so a passage deep in a long parent gets its neighbours, then
        # restore reading order for presentation. Ordering by ordinal alone
        # would hand back the parent's opening passages every time.
        ordinal = _row_get(row, 'passage_ordinal')
        try:
            siblings = index_conn.execute(
                'SELECT id, passage_ordinal, content FROM chunks '
                'WHERE parent_id = ? AND id != ? '
                'ORDER BY (passage_ordinal IS NULL), '
                'ABS(passage_ordinal - ?), passage_ordinal LIMIT ?',
                (str(parent_id), chunk_id, ordinal or 0, _SIBLING_LIMIT),
            ).fetchall()
        except Exception:  # noqa: BLE001
            siblings = []
        siblings = sorted(
            siblings,
            key=lambda sibling: (
                sibling['passage_ordinal'] is None,
                sibling['passage_ordinal'] or 0,
            ),
        )
        context['siblings'] = [
            {
                'chunk_id': str(sibling['id']),
                'passage_ordinal': _row_get(sibling, 'passage_ordinal'),
                'excerpt': _excerpt(sibling['content'], _CONTEXT_EXCERPT_CHARS),
            }
            for sibling in siblings
        ]
        return context
    # Fitting chunks have no parent row: surrounding context is the adjacent
    # sections of the same current source document.
    source_path = _row_get(row, 'source_path')
    section_path = _row_get(row, 'section_path')
    if source_path:
        # Same rule as the parented branch: centre the window on this row's
        # document position rather than returning the document's opening.
        target_rowid = _row_get(row, 'rowid') or 0
        try:
            neighbors = index_conn.execute(
                'SELECT rowid, id, section_path, content FROM chunks '
                'WHERE source_path = ? AND id != ? AND memory_id IS NULL '
                'ORDER BY ABS(rowid - ?), rowid LIMIT ?',
                (str(source_path), chunk_id, target_rowid, _SIBLING_LIMIT),
            ).fetchall()
        except Exception:  # noqa: BLE001
            neighbors = []
        neighbors = sorted(neighbors, key=lambda neighbor: neighbor['rowid'])
        context['siblings'] = [
            {
                'chunk_id': str(neighbor['id']),
                'section_path': _row_get(neighbor, 'section_path'),
                'excerpt': _excerpt(neighbor['content'], _CONTEXT_EXCERPT_CHARS),
            }
            for neighbor in neighbors
        ]
    context['section_path'] = section_path
    return context


def _inspect_corpus_occurrence(index_conn, row) -> dict[str, Any]:
    origin = _row_get(row, 'origin')
    origin_subtype = _row_get(row, 'origin_subtype')
    try:
        row_standing = _standing(origin, origin_subtype).value if origin else None
        row_governance = _governance(origin).value if origin else None
    except ValueError:
        row_standing = row_governance = None
    return {
        'schema_version': INSPECTION_SCHEMA_VERSION,
        'kind': 'evidence_inspection',
        'reference': str(row['id']),
        'lane': 'corpus',
        'occurrence': {
            'chunk_id': str(row['id']),
            'content': row['content'],
            'source': _row_get(row, 'source'),
            'source_path': _row_get(row, 'source_path'),
            'section_path': _row_get(row, 'section_path'),
            'title': _row_get(row, 'title'),
            'origin': origin,
            'origin_subtype': origin_subtype,
            'standing': row_standing,
            'governance': row_governance,
            'workspace_id': _row_get(row, 'workspace_id'),
            'corpus_state': _row_get(row, 'corpus_state'),
            'zone': _row_get(row, 'zone'),
            'corpus_date': _row_get(row, 'corpus_date'),
            'valid_at': _row_get(row, 'valid_at'),
            'invalid_at': _row_get(row, 'invalid_at'),
            'content_type': _row_get(row, 'content_type'),
            'content_types': decode_content_types(_row_get(row, 'content_types')),
            'facet_posteriors': decode_posteriors(_row_get(row, 'facet_posteriors')),
            'facet_confidence': _row_get(row, 'facet_confidence'),
            'classifier_version': _row_get(row, 'classifier_version'),
            'tau_version': _row_get(row, 'tau_version'),
            'identities': {
                'qrel_target_id': _row_get(row, 'qrel_target_id'),
                'source_uid': _row_get(row, 'source_uid'),
                'revision_occurrence_id': _row_get(row, 'revision_occurrence_id'),
                'content_revision_id': _row_get(row, 'content_revision_id'),
                'content_blob_id': _row_get(row, 'content_blob_id'),
                'atom_identity': _row_get(row, 'atom_identity'),
                'passage_content_hash': _row_get(row, 'passage_content_hash'),
                'geometry_version': _row_get(row, 'geometry_version'),
            },
            'parent_id': _row_get(row, 'parent_id'),
            'passage_ordinal': _row_get(row, 'passage_ordinal'),
            'passage_count': _row_get(row, 'passage_count'),
        },
        'context': _corpus_context(index_conn, row),
        # No per-occurrence query/delivery evidence is retained for corpus
        # rows today; absence is stated rather than fabricated.
        'retained_events': None,
        'lineage': None,
        'lineage_note': (
            'corpus occurrence — the source owns any history; Daecore keeps '
            'only the current projection'
        ),
    }


def inspect_evidence(
    reference: str,
    *,
    store=None,
    index_conn=None,
    include_bodies: bool = False,
    events_limit: int = 50,
    events_offset: int = 0,
) -> dict[str, Any]:
    """Resolve one exact recall reference into its retained evidence.

    ``store`` (a MemoryStore) serves memory references; ``index_conn`` (the
    serving index connection) serves corpus references. Either may be None
    when that lane is unavailable — resolution then covers only the supplied
    lane. Raises :class:`StaleEvidenceReference` when neither lane carries
    the reference; a memory id is tried against the store first, everything
    else against the current corpus projection.
    """
    reference = str(reference or '').strip()
    if not reference:
        raise StaleEvidenceReference('empty evidence reference')
    if store is not None:
        record = store.get(reference)
        if record is not None:
            return _inspect_store_record(
                store,
                record,
                include_bodies=include_bodies,
                events_limit=events_limit,
                events_offset=events_offset,
            )
    if index_conn is not None:
        row = _chunk_row(index_conn, reference)
        if row is not None:
            memory_id = _row_get(row, 'memory_id')
            if memory_id and store is not None:
                record = store.get(str(memory_id))
                if record is not None:
                    return _inspect_store_record(
                        store,
                        record,
                        include_bodies=include_bodies,
                        events_limit=events_limit,
                        events_offset=events_offset,
                    )
            return _inspect_corpus_occurrence(index_conn, row)
    raise StaleEvidenceReference(
        f'reference {reference!r} is not present in the current memory store '
        'or serving index. If it came from an earlier recall, the source was '
        'edited, re-chunked, or the record was removed — run recall again for '
        'a current reference; inspection never substitutes similar content.'
    )


__all__ = [
    'INSPECTION_SCHEMA_VERSION',
    'StaleEvidenceReference',
    'inspect_evidence',
]
