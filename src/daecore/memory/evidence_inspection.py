"""One bounded, read-only inspection core serving both evidence lanes.

``inspect_evidence(id)`` resolves one exact returned id — an owned memory,
an imported memory, or a current source-projection occurrence — and returns
the retained evidence behind it. Owned memory exposes exact revision lineage, classifier
posteriors, the derived lifecycle state with its basis event and deadlines,
the typed lifecycle events it earned, and its retained delivered-query
occurrences. Source projections expose only the exact current occurrence plus
its current surrounding source context; Daecore keeps no source revision
chain, and a reference the serving index no longer carries fails explicitly
as stale — similar text is never substituted.

Inspection is strictly read-only: it records no delivery, use, tier,
attention, or query credit, invokes no model, and generates no summary. The
MCP tool and the operator CLI share this one core.
"""
from __future__ import annotations

import base64
import binascii
import json
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from daecore.classifier_inputs import input_digest, memory_input
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY, passage_basis, source_date
from daecore.memory.correction import first_recorded_at
from daecore.memory.correction_state import retirement_review
from daecore.memory.records.citations import citations_revision_for
from daecore.memory.records.continuity_provenance import (
    CONTINUITY_PROVENANCE_KEY,
    CONTINUITY_TRANSFER_SUBTYPE,
    describe_continuity_provenance,
)
from daecore.memory.records.contracts import (
    ANNOTATIONS_KEY,
)
from daecore.memory.records.coordinates import governance as _governance
from daecore.memory.records.lifecycle import (
    AUTO_PROMOTION_DISTINCT_DATES,
    derive_lifecycle,
    stamp_lifecycle,
)
from daecore.memory.records.origin_rights import memory_date
from daecore.memory.records.schema import MemoryRecord
from daecore.storage.database import DB_ERRORS, is_database_interruption
from daecore.time_utils import format_time, utc_now

SOURCE_CONTEXT_UNAVAILABLE = 'Source context could not be read; surrounding passages are unknown here, not absent.'

_EVENTS_PAGE_MAX = 200
_EVENTS_PAGE_DEFAULT = 50
_SIBLING_LIMIT = 8
_CONTEXT_EXCERPT_CHARS = 400
_PARENT_EXCERPT_CHARS = 1200
_QUERY_OCCURRENCE_LIMIT = 50
_CURSOR_VERSION = 2


class ClassificationState(str, Enum):
    """Whether a record's text is labeled by the current classifier.

    ``COMPLETE`` means a label exists for its exact text under the current
    classifier contract; ``PENDING`` means labeling has not reached it yet;
    ``UNAVAILABLE`` means no classifier is staged.
    """

    COMPLETE = "complete"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


def classification_state(*, contract: str | None, labeled: bool) -> ClassificationState:
    """Classify the read's exact input under its captured inference contract."""
    if contract is None:
        return ClassificationState.UNAVAILABLE
    return ClassificationState.COMPLETE if labeled else ClassificationState.PENDING


def _label_payload(store, digest: bytes, *, contract: str | None) -> dict[str, Any]:
    """Optional labels for display; a failed read cannot invent a negative label."""
    labels = {}
    readable = contract is None
    if contract is not None and store is not None:
        try:
            labels = store.facet_labels([digest], contract=contract)
            readable = True
        except Exception:  # noqa: BLE001 -- display still returns the exact evidence with unknown labels
            pass
    label = labels.get(digest)
    return {
        'content_types': list(label.content_types) if label is not None else None,
        'facet_posteriors': dict(label.posteriors) if label is not None else None,
        'classifier_version': label.classifier_version if label is not None else None,
        'tau_version': label.tau_version if label is not None else None,
        'classification': classification_state(contract=contract, labeled=label is not None).value if readable else None,
    }


class StaleEvidenceReference(LookupError):
    """The reference resolves to no current record or serving occurrence.

    A recall handed out this reference against an earlier state: the source
    was edited, re-chunked, or removed since. Run recall again for a current
    reference — inspection never retargets to similar text.
    """


class InvalidContinuation(ValueError):
    """The supplied continuation token is not one this surface issued."""


class DocumentTextUnavailable(LookupError):
    """An indexed records file has passages but keeps no document text."""


def _encode_cursor(payload: dict[str, Any]) -> str:
    """One opaque continuation token — never a set of caller-tunable offsets."""
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return base64.urlsafe_b64encode(raw.encode('utf-8')).decode('ascii').rstrip('=')


def _decode_cursor(cursor: str | None) -> dict[str, Any]:
    if not cursor:
        return {}
    padded = cursor + '=' * (-len(cursor) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode('ascii')))
    except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
        raise InvalidContinuation(
            'continuation token is not one this surface issued; '
            'call inspect again without a cursor'
        ) from exc
    if not isinstance(payload, dict):
        raise InvalidContinuation('continuation token payload is malformed')
    # The version is CHECKED, not merely carried. An unchecked field is not a
    # version, and the day a second layout ships an old token would be read
    # under the new rules instead of refused.
    if payload.get('v') != _CURSOR_VERSION:
        raise InvalidContinuation(
            'continuation token was issued under a different pagination '
            'layout; call inspect again without a cursor'
        )
    return payload


def _require_cursor_reference(page: dict[str, Any], reference: str) -> None:
    """Refuse a token issued for a different reference.

    The token carries an offset into ONE record's event list. Applied to
    another record it does not fail — it silently returns that record's events
    from an unrelated position, which reads as a complete page of evidence
    while quietly omitting everything before the offset.
    """
    issued_for = page.get('reference')
    if issued_for is not None and str(issued_for) != reference:
        raise InvalidContinuation(
            f'continuation token was issued for {str(issued_for)!r}, not '
            f'{reference!r}; call inspect again without a cursor'
        )


def _time(value) -> str | None:
    return format_time(value) if value is not None else None


def _shown_text(text: str | None, limit: int) -> dict[str, Any]:
    """``text`` whole as ``content``, or a prefix within ``limit`` characters,
    preferring whole words and marked ``shortened`` with the original length."""
    if text is None:
        return {}
    text = str(text)
    if len(text) <= limit:
        return {'content': text}
    from daecore.documents.excerpts import bounded_prefix

    return {'content': bounded_prefix(text, limit), 'shortened': True, 'original_chars': len(text)}


def _lifecycle_payload(record: MemoryRecord, *, now, state) -> dict[str, Any] | None:
    """The derived lifecycle state with the exact evidence behind it.

    The record is stamped from ``state``, the one event-derived lifecycle,
    before this runs, so every value here is that derivation or computed from
    it plus the clock — never a separate authority. ``basis_event_*`` names
    the exact qualifying event the current deadline runs from, so the
    derivation is inspectable rather than asserted. Its fields keep their
    stored form, and its sentences name the fields that hold their times
    rather than repeating them, so every reader shows each time once.
    """
    if record.tier_mode is None:
        return None
    tier = record.effective_tier(now)
    attention = record.attention_state(now)
    if attention is None:
        attention_reason = 'no owned-memory attention lifecycle applies'
    elif attention.value == 'active':
        attention_reason = (
            'active: inspection time is before the stored dormancy boundary (dormant_at)'
        )
    else:
        attention_reason = (
            'dormant: inspection time is on or after the stored dormancy boundary (dormant_at)'
        )
    if record.auto_long_until is not None and now < record.auto_long_until:
        tier_reason = (
            'long-term automatically through auto_long_until, from recurring delivery evidence'
        )
    elif attention is not None and attention.value == 'dormant':
        tier_reason = (
            'short-term automatically; dormant, so the next qualifying event '
            'opens a new active period and promotion evidence starts again'
        )
    else:
        tier_reason = (
            'short-term automatically; credited on '
            f'{state.active_period_credited_days} distinct UTC day(s) in the '
            f'current active period, {AUTO_PROMOTION_DISTINCT_DATES} promote'
        )
    return {
        'effective_tier': tier.value if tier else None,
        'attention': attention.value if attention else None,
        'dormant_at': _time(record.dormant_at),
        'auto_long_until': _time(record.auto_long_until),
        'basis_event_id': record.dormancy_basis_event_id,
        'basis_event_type': record.dormancy_basis_event_type,
        'basis_event_at': _time(record.dormancy_basis_event_at),
        'policy_id': record.lifecycle_policy_id,
        'credited_deliveries': state.credited_deliveries,
        'last_credited_at': _time(state.last_credited_at),
        'attention_reason': attention_reason,
        'tier_reason': tier_reason,
        'basis_reason': (
            'latest qualifying lifecycle anchor is '
            f'{record.dormancy_basis_event_type} (basis_event_at)'
        ),
    }


def _record_payload(record: MemoryRecord, *, show=None) -> dict[str, Any]:
    """Exact per-revision record evidence, typed by axis; ``show`` renders times in its sentences."""
    return {
        **memory_date(record.origin, record.created_at, record.metadata),
        'id': record.id,
        'incarnation_id': record.incarnation_id,
        'revision_identity': record.correction_revision_identity,
        'current': record.is_current,
        'content': record.content,
        'origin': record.origin.value,
        'origin_subtype': record.origin_subtype,
        'governance': _governance(record.origin).value,
        'workspace_id': record.workspace_id,
        'created_at': _time(record.created_at),
        # The earliest date corrections carried from the memories it replaced.
        'first_recorded_at': _time(first_recorded_at(record)) if record.created_at else None,
        'updated_at': _time(record.updated_at),
        'invalid_at': _time(record.invalid_at),
        'linked_memory_ids': list(record.linked_memory_ids),
        'provenance': dict(record.evidence),
        'citations': [dict(entry) for entry in record.citations],
        'citations_revision': citations_revision_for(record) if record.is_owned else None,
        'metadata': {key: value for key, value in record.metadata.items()
                     if key != ANNOTATIONS_KEY},
        'continuity': _continuity_payload(record, show=show),
    }


def _annotations_payload(record: MemoryRecord) -> dict[str, Any]:
    """Every note in full: its ``note_id``, current ``revision``, text, and
    who last wrote it and when. A note keeps no earlier versions."""
    from daecore.memory.records.annotations import active_annotations

    active = active_annotations(record)
    return {'active': active, 'active_total': len(active)}


def _continuity_payload(record: MemoryRecord, *, show=None) -> dict[str, Any] | None:
    """Explain a memory that came from another device, in plain words.

    Owned memory converted by a continuity transfer looks exactly like memory
    written here, because that is what it is. The description says where the
    wording came from without implying a source anyone could still sync,
    correct, or reconnect.
    """
    provenance = (record.metadata or {}).get(CONTINUITY_PROVENANCE_KEY)
    if not isinstance(provenance, dict):
        return None
    converted = record.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE
    return {
        'converted': converted,
        'kinds': list(provenance.get('kinds') or ()),
        'first_seen_at': provenance.get('first_seen_at'),
        'last_seen_at': provenance.get('last_seen_at'),
        'combined': provenance.get('combined'),
        'summary': describe_continuity_provenance(provenance, converted=converted, show=show),
    }


def _events_payload(
    events, memory_id: str, *, limit: int, offset: int,
    classifier_installed: bool,
) -> dict[str, Any]:
    """Typed events in durable append order, including received history."""
    limit = max(1, min(int(limit), _EVENTS_PAGE_MAX))
    offset = max(0, int(offset))
    rows = events
    page = rows[offset:offset + limit]
    next_offset = offset + len(page)
    return {
        'total': len(rows),
        'returned': len(page),
        'rows': [event.to_dict() for event in page],
        'continuation': (
            _encode_cursor({
                'v': _CURSOR_VERSION,
                # Bound to the record it pages, so the token cannot be replayed
                # against another one.
                'reference': memory_id,
                'events_offset': next_offset,
                'classifier_installed': classifier_installed,
            })
            if next_offset < len(rows)
            else None
        ),
    }


def _delivered_queries_payload(store, memory_id: str) -> dict[str, Any]:
    """Bounded newest delivered queries plus their exact retained count.

    An occurrence proves the daemon completed its response write, not that
    the host received or used it. ``lifecycle_credit`` marks the top-ten
    links that earned a qualifying return event;
    a lower-ranked link is retained evidence without credit.
    """
    empty = {'total': 0, 'returned': 0, 'truncated': False, 'rows': []}
    reader = getattr(store, 'query_occurrences_for_record', None)
    if not callable(reader):
        return empty
    try:
        rows = reader(memory_id, limit=_QUERY_OCCURRENCE_LIMIT)
        counter = getattr(store, 'query_occurrence_count_for_record', None)
        total = int(counter(memory_id)) if callable(counter) else len(rows)
    except Exception:  # noqa: BLE001 — inspection degrades, never breaks
        return {**empty, 'unavailable': True}
    return {
        'total': total,
        'returned': len(rows),
        'truncated': total > len(rows),
        'rows': rows,
    }


def _inspect_store_record(
    store,
    observation,
    *,
    include_bodies: bool,
    events_limit: int,
    events_offset: int,
    contract: str | None,
    classifier_installed: bool,
    now,
    show=None,
    lineage_after: int | None = None,
    citations=None,
    names=None,
) -> dict[str, Any]:
    record = observation.record
    owned = record.is_owned
    # One indexed read serves the events page and detailed lifecycle history.
    # Recall uses materialized labels and does not read these events.
    events = store.subject_events_for_record(record.id)
    state = None
    if owned:
        state = derive_lifecycle(created_at=record.created_at, events=events, now=now)
        stamp_lifecycle(record, state)
    payload: dict[str, Any] = {
        'kind': 'evidence_inspection',
        'id': record.id,
        'lane': 'owned_memory' if owned else 'mirrored_memory',
        'record': {
            **_record_payload(record, show=show),
            'memory_revision': observation.memory_revision,
            **(_label_payload(store, input_digest(memory_input(record.content)), contract=contract)
               if classifier_installed else {}),
        },
        'events': _events_payload(
            events if classifier_installed else [event for event in events
                                                 if event.event_type not in {'classified', 'restamped'}],
            record.id, limit=events_limit, offset=events_offset, classifier_installed=classifier_installed,
        ),
    }
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import record_is_consented
    from daecore.memory.read_facts import MemoryRead

    consent = consent_state()
    read = MemoryRead(store, citations=citations, names=names,
                      admit=lambda item: record_is_consented(item, consent))
    payload['read_facts'] = read.facts(observation)
    payload['names'] = read.names_details(record)
    payload['read_state'] = [observation.memory_revision]
    payload['annotations'] = _annotations_payload(record)
    if owned:
        review = retirement_review(store, observation)
        if not record.is_current:
            payload['retirement'] = review.facts
        elif review.facts.get('adoption') is not None:
            payload['adoption'] = review.facts['adoption']
        payload['lifecycle'] = _lifecycle_payload(record, now=now, state=state)
        payload['delivered_queries'] = _delivered_queries_payload(store, record.id)
        from daecore.memory.records.succession import successor_matches

        count = store.predecessor_count(record.id, consent=consent)
        successor = store.observe_record(record.superseded_by) if record.superseded_by else None
        if successor is not None and (not successor_matches(record, successor.record)
                                      or not read.admit(successor.record) or successor.record.pending_winner_for):
            successor = None
        payload['related_bodies_total'] = count + int(successor is not None)
        if 'retirement' in payload and successor is None:
            payload['retirement'].pop('replaced_by', None)
        if lineage_after is not None:
            lineage = read.lineage(record, after=lineage_after)
            # Lineage pages stay valid while this memory and its relationships are unchanged.
            payload['read_state'].append(lineage.pop('membership'))
            payload['lineage'] = lineage
        if include_bodies:
            # Bodies stay exact for correction and audit diffing. The CLI reads
            # them whole; the MCP adapter pages this fresh set by body identity.
            bodies: dict[str, str] = {}
            body_dates = {}
            revisions: dict[str, str] = {}
            for identity in store.predecessor_ids(record.id, after='', limit=count, consent=consent):
                observed = store.observe_record(identity)
                if observed is not None:
                    bodies[identity] = observed.record.content
                    body_dates[identity] = memory_date(observed.record.origin, observed.record.created_at,
                                                       observed.record.metadata)
                    revisions[identity] = observed.memory_revision
            if successor is not None:
                bodies[successor.record.id] = successor.record.content
                body_dates[successor.record.id] = memory_date(successor.record.origin, successor.record.created_at,
                                                              successor.record.metadata)
                revisions[successor.record.id] = successor.memory_revision
            payload['expanded_bodies'] = dict(sorted(bodies.items()))
            payload['body_dates'] = body_dates
            payload['memory_revisions'] = revisions
    else:
        # Mirrored records (imported): the external source owns any history,
        # and they carry no Daecore lifecycle at all. Owned annotations
        # survive on the record itself; no revision chain is fabricated.
        payload['lifecycle'] = None
        payload['delivered_queries'] = None
        payload['lineage'] = None
        payload['lineage_note'] = (
            'mirrored record — the external source owns content history and '
            'liveness; local notes appear in annotations'
        )
    return payload


def _chunk_row(index_conn, chunk_id: str):
    try:
        row = index_conn.execute(
            'SELECT rowid, * FROM chunks WHERE id = ?', (chunk_id,),
        ).fetchone()
    except Exception:  # noqa: BLE001 — a missing table/column reads as absent
        return None
    if row is None:
        return None
    from daecore.storage.index.payloads import hydrate_text_rows

    return hydrate_text_rows(index_conn, [row])[0]


def _row_get(row, key):
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def _row_epoch_time(row, key) -> str | None:
    """An index row's epoch-second column as the ISO instant every tool emits.

    `chunks.created_at` is INTEGER epoch seconds while the canonical record
    columns are formatted strings. Both reach the caller under the same key,
    so the integer is converted here rather than making one inspection
    payload carry two shapes for one field name.
    """
    value = _row_get(row, key)
    if value is None:
        return None
    try:
        return format_time(datetime.fromtimestamp(int(value), tz=UTC))
    except (OSError, OverflowError, TypeError, ValueError):
        return None


def _row_instant(row, key) -> str | None:
    """An index row's fixed-precision instant in the shape every tool emits."""
    value = _row_get(row, key)
    if not value:
        return None
    try:
        return format_time(datetime.fromisoformat(str(value)))
    except ValueError:
        return None


def _corpus_context(index_conn, row) -> dict[str, Any]:
    """Optional context may be unknown without retracting the exact passage."""
    try:
        return _read_corpus_context(index_conn, row)
    except DB_ERRORS as exc:
        if is_database_interruption(exc):
            raise
        return {'unavailable': True}


def _read_corpus_context(index_conn, row) -> dict[str, Any]:
    """Current surrounding source context for one exact occurrence."""
    from daecore.storage.index.payloads import hydrate_text_rows, read_texts

    context: dict[str, Any] = {'siblings': []}
    parent_id = _row_get(row, 'parent_id')
    workspace_id = _row_get(row, 'workspace_id')
    source_uid = _row_get(row, 'source_uid')
    source_uid = bytes.fromhex(source_uid) if source_uid else None
    chunk_id = str(row['id'])
    if parent_id and str(parent_id) != chunk_id:
        parent = index_conn.execute(
            'SELECT content_ref, date, corpus_date, metadata, updated_at FROM chunk_parents WHERE id = ?',
            (str(parent_id),),
        ).fetchone()
        if parent is not None and (shown := _shown_text(
                read_texts(index_conn, [parent['content_ref']])[0], _PARENT_EXCERPT_CHARS)):
            context['parent'] = {**shown, **source_date(parent)}
        # Surrounding, not leading: order by distance from THIS occurrence's
        # ordinal so a passage deep in a long parent gets its neighbours, then
        # restore reading order for presentation. Ordering by ordinal alone
        # would hand back the parent's opening passages every time.
        ordinal = _row_get(row, 'passage_ordinal')
        siblings = index_conn.execute(
            'SELECT id, passage_ordinal, content_ref, date, corpus_date, metadata, updated_at FROM chunks '
            'WHERE parent_id = ? AND workspace_id IS ? AND source_uid_bytes IS ? '
            'AND id != ? AND memory_id IS NULL '
            'ORDER BY (passage_ordinal IS NULL), '
            'ABS(passage_ordinal - ?), passage_ordinal LIMIT ?',
            (str(parent_id), workspace_id, source_uid, chunk_id, ordinal or 0, _SIBLING_LIMIT),
        ).fetchall()
        siblings = sorted(
            hydrate_text_rows(index_conn, siblings),
            key=lambda sibling: (
                sibling['passage_ordinal'] is None,
                sibling['passage_ordinal'] or 0,
            ),
        )
        context['siblings'] = [
            {
                'id': str(sibling['id']),
                'passage_ordinal': _row_get(sibling, 'passage_ordinal'),
                **_shown_text(sibling['content'], _CONTEXT_EXCERPT_CHARS),
                **source_date(sibling),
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
        neighbors = index_conn.execute(
            'SELECT rowid, id, section_path, content_ref, date, corpus_date, metadata, updated_at FROM chunks '
            'WHERE source_path = ? AND workspace_id IS ? AND source_uid_bytes IS ? '
            'AND id != ? AND memory_id IS NULL '
            'ORDER BY ABS(rowid - ?), rowid LIMIT ?',
            (str(source_path), workspace_id, source_uid, chunk_id, target_rowid, _SIBLING_LIMIT),
        ).fetchall()
        neighbors = sorted(hydrate_text_rows(index_conn, neighbors), key=lambda neighbor: neighbor['rowid'])
        context['siblings'] = [
            {
                'id': str(neighbor['id']),
                'section_path': _row_get(neighbor, 'section_path'),
                **_shown_text(neighbor['content'], _CONTEXT_EXCERPT_CHARS),
                **source_date(neighbor),
            }
            for neighbor in neighbors
        ]
    context['section_path'] = section_path
    return context


def _inspect_corpus_occurrence(index_conn, row, *, store, contract: str | None,
                               classifier_installed: bool) -> dict[str, Any]:
    origin = _row_get(row, 'origin')
    origin_subtype = _row_get(row, 'origin_subtype')
    try:
        row_governance = _governance(origin).value if origin else None
    except ValueError:
        row_governance = None
    try:
        metadata = json.loads(_row_get(row, 'metadata') or '{}')
    except (ValueError, TypeError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    source_document = metadata.get('source_document') if isinstance(metadata, dict) else None
    return {
        'kind': 'evidence_inspection',
        'id': str(row['id']),
        'lane': 'source_projection',
        'occurrence': {
            **source_date({**dict(row), 'metadata': metadata}),
            'id': str(row['id']),
            'content': row['content'],
            'source': _row_get(row, 'source'),
            'source_path': _row_get(row, 'source_path'),
            'section_path': _row_get(row, 'section_path'),
            'title': _row_get(row, 'title'),
            'origin': origin,
            'origin_subtype': origin_subtype,
            'governance': row_governance,
            'workspace_id': _row_get(row, 'workspace_id'),
            'corpus_state': _row_get(row, 'corpus_state'),
            # The passage's own date and its document's date, each a day or a
            # UTC instant; when this text was first indexed; and when the
            # source's current revision was first seen.
            'date': _row_get(row, 'date'),
            'corpus_date': _row_get(row, 'corpus_date'),
            'corpus_date_basis': passage_basis('corpus_date', metadata.get(CORPUS_DATE_BASIS_KEY)),
            'created_at': _row_epoch_time(row, 'created_at'),
            'updated_at': _row_instant(row, 'updated_at'),
            **(_label_payload(store, bytes(row['classifier_input_digest']), contract=contract)
               if classifier_installed else {}),
            **({'source_document': source_document} if isinstance(source_document, dict) else {}),
            'identities': {
                'qrel_target_id': _row_get(row, 'qrel_target_id'),
                'source_uid': _row_get(row, 'source_uid'),
                'revision_occurrence_id': _row_get(row, 'revision_occurrence_id'),
                'content_revision_id': _row_get(row, 'content_revision_id'),
                'content_blob_id': _row_get(row, 'content_blob_id'),
                'atom_identity': _row_get(row, 'atom_identity'),
                'passage_content_hash': _row_get(row, 'passage_content_hash'),
            },
            'parent_id': _row_get(row, 'parent_id'),
            'passage_ordinal': _row_get(row, 'passage_ordinal'),
            'passage_count': _row_get(row, 'passage_count'),
        },
        'context': _corpus_context(index_conn, row),
        # Source projections carry no Daecore lifecycle, revision chain, or
        # per-occurrence delivery history. Absence is stated, never fabricated.
        'lifecycle': None,
        'delivered_queries': None,
        'lineage': None,
        'lineage_note': (
            'source projection — the source owns any history; Daecore keeps '
            'only the current projection'
        ),
        'source_note': (
            'This is the indexed snapshot, not a read of the current source. '
            'Use the stored source path and its workspace location with the host\'s '
            'source-access tools when currency or conflicting evidence matters. '
            'If a relative path has no workspace location, resolve its base explicitly; '
            'do not assume the current directory. '
            'Correct the source only within existing authority; if access or ownership '
            'blocks repair, report the unresolved conflict. An unchanged source can still be wrong.'
        ),
    }


def _inspect_document(conn, reference: str) -> dict[str, Any]:
    """Read a file or heading subtree from one indexed text revision."""
    from daecore.storage.index.document_state import read_document_by_id

    placed = conn.execute('SELECT document_id FROM document_outline WHERE id = ?', (reference,)).fetchone()
    file_id = str(placed[0]) if placed is not None else reference
    stored = read_document_by_id(conn, file_id, include_text=True, include_navigation=False)
    if stored is None:
        raise StaleEvidenceReference('the indexed document is no longer available')
    if stored.format == 'records':
        raise DocumentTextUnavailable('records files keep indexed passages, not document text; inspect a returned passage')
    if stored.text is None or reference not in stored.entry_ids:
        raise StaleEvidenceReference('the indexed document or heading is no longer available')
    entry = stored.entries[stored.entry_ids.index(reference)]
    content = stored.text.encode('utf-8')[entry.start:entry.subtree_end].decode('utf-8')
    document = {
        'id': reference, 'workspace_id': stored.workspace_id, 'source_path': stored.source_path,
        'section_path': ' > '.join(entry.path), 'corpus_state': stored.corpus_state,
        'content': content, 'text_revision': stored.text_sha256,
        'recorded_at': stored.recorded_at, 'time_basis': stored.time_basis,
    }
    if stored.extraction is not None:
        document['source_document'] = {key: value for key, value in stored.extraction.items() if key != 'sections'}
        if entry.ordinal:
            document['source_document']['locations'] = [section['location'] for section in stored.extraction['sections']
                                                       if section['heading'] == entry.title]
    return {'kind': 'evidence_inspection', 'id': reference, 'lane': 'source_document',
            'document': document}


def inspect_evidence(
    reference: str,
    *,
    store=None,
    index_conn=None,
    include_bodies: bool = False,
    cursor: str | None = None,
    now=None,
    selections=None,
    show=None,
    classifier_installed: bool | None = None,
    lineage_after: int | None = None,
    citations=None,
    names_factory=None,
) -> dict[str, Any]:
    """Resolve one exact recall reference into its retained evidence.

    ``store`` (a MemoryStore) serves memory references; ``index_conn`` (the
    serving index connection) serves source-projection references. Either may
    be None when that lane is unavailable — resolution then covers only the
    supplied lane. Raises :class:`StaleEvidenceReference` when neither lane
    carries the reference; a memory id is tried against the store first,
    everything else against the current source projection.

    ``cursor`` is one opaque continuation token this surface issued; it is the
    only pagination control, so no offsets or limits leak into the public
    call. A token that is unreadable, carries a different layout version, or
    was issued for another reference is refused rather than silently reset or
    applied to the wrong record's event list.

    ``selections`` names, per kind, the accessible evidence for both full and
    shortened references, so hidden evidence cannot be read or cause ambiguity.
    ``show`` renders the times named in its sentences; every time field keeps
    its stored form, which enrichment and duplicate checks compare.
    """
    reference = str(reference or '').strip()
    if not reference:
        raise StaleEvidenceReference('empty evidence reference')
    from daecore.memory.reference import resolve_evidence_reference

    reference = resolve_evidence_reference(
        reference,
        store=store,
        index_conn=index_conn,
        selections=selections,
    )
    page = _decode_cursor(cursor)
    from daecore.classifier_installation import installed
    from daecore.inference.roles.classifier import current_contract

    classifier_installed = installed() if classifier_installed is None else classifier_installed
    if page and page.get('classifier_installed') is not classifier_installed:
        raise InvalidContinuation('classifier capability changed; call inspect again without a cursor')
    contract = current_contract() if classifier_installed else None
    at = now or utc_now()
    events_offset = int(page.get('events_offset', 0) or 0)
    events_limit = _EVENTS_PAGE_DEFAULT
    def memory_inspection(memory_id):
        with store.backend.query_snapshot() as reader:
            observation = reader.observe_record(memory_id)
            if observation is None:
                return None
            _require_source_consent(observation.record)
            _require_cursor_reference(page, observation.record.id)
            return _inspect_store_record(
                reader, observation, include_bodies=include_bodies, events_limit=events_limit,
                events_offset=events_offset, contract=contract, classifier_installed=classifier_installed,
                now=at, show=show, lineage_after=lineage_after, citations=citations,
                names=names_factory(reader) if names_factory is not None else None,
            )

    if store is not None and reference.startswith(('mem_', 'imp_')):
        payload = memory_inspection(reference)
        if payload is not None:
            return payload
    if index_conn is not None:
        if reference.startswith('doc_'):
            if page:
                raise InvalidContinuation('an events cursor cannot continue document text')
            return _inspect_document(index_conn, reference)
        row = _chunk_row(index_conn, reference)
        if row is not None:
            row_memory_id = _row_get(row, 'memory_id')
            if row_memory_id and store is not None:
                payload = memory_inspection(str(row_memory_id))
                if payload is not None:
                    return payload
            if page:
                # A corpus occurrence has no paginated section, so it never
                # issued a token. Accepting one here would silently ignore it.
                raise InvalidContinuation(
                    f'reference {reference!r} resolves to a source occurrence, '
                    'which is not paginated; call inspect again without '
                    'a cursor'
                )
            return _inspect_corpus_occurrence(index_conn, row, store=store, contract=contract,
                                              classifier_installed=classifier_installed)
    raise StaleEvidenceReference(
        f'reference {reference!r} is not present in the current memory store '
        'or serving index. If it came from an earlier recall, the source was '
        'edited, re-chunked, or the record was removed — run recall again for '
        'a current reference; inspection never substitutes similar content.'
    )


def _require_source_consent(record) -> None:
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record):
        raise StaleEvidenceReference(
            f'reference {record.id!r} belongs to a disconnected native source; '
            'run `daecore sources` to inspect its source state'
        )


__all__ = [
    'SOURCE_CONTEXT_UNAVAILABLE',
    'ClassificationState',
    'classification_state',
    'DocumentTextUnavailable',
    'InvalidContinuation',
    'StaleEvidenceReference',
    'inspect_evidence',
]
