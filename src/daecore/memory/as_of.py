"""Historical substitution of the already selected current relevance prefix.

Retained versions inherit their selected slot, without historical relevance
probability or lifecycle credit. Discovery of other old records belongs to
keyword timeline pagination, not this post-ranking transform.
"""
from __future__ import annotations

import hashlib
from contextlib import closing, nullcontext
from datetime import UTC, datetime

from daecore.memory.coordinates import governance
from daecore.memory.correction import annotations_for, correction_summary
from daecore.memory.schema import MemoryRecord
from daecore.time_utils import utc_now

# The response cannot carry an unbounded merge fan-in. This bounds returned
# payloads only; a long chain with one matching version has no depth cutoff.
_MAX_HISTORICAL_VERSIONS = 256


class HistoricalContextTooLarge(ValueError):
    """Retained versions exceed one recall packet; timeline can page them."""


def parse_as_of(value: str) -> datetime:
    """Parse an ``as_of`` timestamp, fail-closed.

    Accepts an ISO-8601 date or datetime (``2026-03-01`` or
    ``2026-03-01T12:00:00Z``). A naive value is read as UTC. Raises
    ``ValueError`` on anything unparseable — an unparseable ``as_of`` must
    ERROR, never silently fall back to "now" (the original foot-gun this
    feature removes).
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError('as_of must be a non-empty ISO-8601 timestamp')
    raw = value.strip().replace('Z', '+00:00')
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as e:
        raise ValueError(
            f'as_of {value!r} is not an ISO-8601 timestamp '
            f'(e.g. 2026-03-01 or 2026-03-01T12:00:00Z): {e}'
        ) from None
    return _aware(parsed)


def _aware(dt: datetime | None) -> datetime | None:
    """Normalize to tz-aware UTC so chain timestamps and T compare safely."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


_MIN_AWARE = datetime.min.replace(tzinfo=UTC)


def _record_labels(
    record: MemoryRecord,
    *,
    now: datetime,
) -> dict[str, object]:
    """Project one record through the current coordinate vocabulary."""

    from daecore.memory.index_projection import index_content_types

    return {
        # Settlement identity travels with the substitution. Without it a
        # resurrected owned revision renders as `source_projection` — a false
        # governance claim about the record — and a historical response cannot
        # tell an owned revision from a mirrored one.
        "kind": "owned_memory" if record.is_owned else "source_projection",
        "revision_identity": record.correction_revision_identity,
        "tier_mode": record.tier_mode.value if record.tier_mode else None,
        "tier": (tier.value if (tier := record.effective_tier(now)) else None),
        "attention": (
            attention.value if (attention := record.attention_state(now)) else None
        ),
        "origin": record.origin.value,
        "origin_subtype": record.origin_subtype,
        "governance": governance(record.origin).value,
        "zone": record.zone,
        "content_types": index_content_types(record),
        "facet_posteriors": record.facet_posteriors,
        "classifier_version": record.classifier_version,
        "tau_version": record.tau_version,
        "correction": correction_summary(record),
        "annotations_summary": annotations_for(record),
        "current": record.is_current,
    }


def _substitute(
    item: dict,
    record: MemoryRecord,
    *,
    now: datetime,
) -> dict:
    """Overlay a resurrected predecessor onto a head's result slot.

    Keeps the selected position, then swaps revision identity, content and
    descriptive coordinates. Historical replacements carry no relevance score.
    """
    out = dict(item)
    out['memory_id'] = record.id
    out['text'] = record.content
    out['content'] = record.content
    out['chunk_id'] = None  # the predecessor is reaped — no live index chunk
    out.update(_record_labels(record, now=now))
    return out


def resolve_selected_as_of(items: tuple[dict, ...], at: datetime, store_factory, *, now=None):
    """Substitute only selected evidence, keeping co-valid versions in one slot.

    There is no historical search or expansion into new ranked identities.
    Results outside the period move to a content-free unranked sidecar.
    """
    from daecore.memory.backend_errors import MemoryQueryChanged, MemoryStoreIntegrityError
    from daecore.memory.native_import import consent_state
    from daecore.sync.consent import imported_record_is_eligible

    now = now or utc_now()
    memory_ids_by_slot = []
    for item in items:
        ids = {ref['memory_id'] for ref in item.get('provenance', ()) if ref.get('memory_id')}
        if item.get('channel') == 'generated_memory' and item.get('memory_id'):
            ids.add(item['memory_id'])
        memory_ids_by_slot.append(ids)
    needs_memory = any(memory_ids_by_slot)
    consent = consent_state() if needs_memory else None
    resolved, outside = [], []
    historical_count = 0
    store = store_factory() if needs_memory else None
    if needs_memory and store is None:
        from daecore.memory.store import StoreNotProvisionedError

        raise StoreNotProvisionedError('historical memory is not provisioned')
    with (store.backend.query_snapshot() if needs_memory else nullcontext(None)) as reader:
        for rank, (item, memory_ids) in enumerate(zip(items, memory_ids_by_slot, strict=True), 1):
            slot = {**item, 'rank': rank, 'rank_inherited': True,
                    'usefulness_probability': None, 'selection_confident': False,
                    'ranked_text_id': item.get('search_text_id')}
            slot.pop('score', None)
            slot.pop('rerank_score', None)
            historical = {}
            unreadable = False
            for memory_id in sorted(memory_ids):
                try:
                    head = reader.get_record(memory_id)
                except MemoryStoreIntegrityError:
                    unreadable = True
                    continue
                if head is None or not head.is_current or not imported_record_is_eligible(head, consent):
                    raise MemoryQueryChanged('selected memory eligibility changed before historical resolution')
                with closing(reader.historical_versions_at(head.id, at)) as versions:
                    for version in versions:
                        if version is None:
                            unreadable = True
                            continue
                        if imported_record_is_eligible(version, consent) and version.id not in historical:
                            historical_count += 1
                            if historical_count > _MAX_HISTORICAL_VERSIONS:
                                raise HistoricalContextTooLarge('too many historical versions for one recall; use recall_timeline to page retained revisions')
                            historical[version.id] = version
            if unreadable:
                outside.append({'reference': item.get('memory_id') or item.get('chunk_id'),
                                'ranked_text_id': item.get('search_text_id'), 'reason': 'memory_record_unreadable'})
            if historical:
                versions = []
                for version in sorted(historical.values(), key=lambda record: (_aware(record.created_at) or _MIN_AWARE, record.id)):
                    restored = _substitute(slot, version, now=now)
                    restored['created_at'] = version.created_at.isoformat() if version.created_at else None
                    restored['revised_at'] = restored['created_at']
                    restored['search_text_id'] = hashlib.sha256(version.content.encode('utf-8')).hexdigest()
                    restored['provenance'] = [{'id': version.id, 'memory_id': version.id}]
                    restored['provenance_count'] = 1
                    versions.append(restored)
                if len(versions) == 1:
                    slot = versions[0]
                else:
                    slot['text'] = ''
                    slot['historical_versions'] = versions
                resolved.append(slot)
                continue
            if not memory_ids:
                start, end = item.get('served_from'), item.get('served_to')
                if start and parse_as_of(start) <= at and (not end or at < parse_as_of(end)):
                    resolved.append(slot)
                    continue
            if not unreadable:
                outside.append({'reference': item.get('memory_id') or item.get('chunk_id'),
                                'ranked_text_id': item.get('search_text_id'), 'reason': 'out_of_period'})
        if needs_memory and consent_state() != consent:
            raise MemoryQueryChanged('memory consent changed during historical resolution')
    return tuple(resolved), outside
