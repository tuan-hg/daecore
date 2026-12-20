"""Local inspection times and unambiguous labels for one CLI reply."""
from __future__ import annotations

from daecore.evidence_identity import EvidenceIdentityError, abbreviate_many, parse_canonical
from daecore.memory.name_support import NAME_DETAILS_TIME_PATHS
from daecore.memory.read_facts import READ_FACT_TIME_PATHS

INSPECTION_TIMES = (
    *NAME_DETAILS_TIME_PATHS,
    *(('read_facts', *path) for path in READ_FACT_TIME_PATHS),
    ('lineage', 'events', '[]', 'at'),
    ('lineage', 'corrections_with_forgotten_predecessors', '[]', 'at'),
    ('retirement', 'retired_at'), ('retirement', 'adoption', 'at'), ('adoption', 'at'),
    ('record', 'created_at'), ('record', 'first_recorded_at'), ('record', 'updated_at'),
    ('record', 'recorded_at'), ('occurrence', 'recorded_at'), ('document', 'recorded_at'),
    ('body_dates', '*', 'recorded_at'),
    ('context', 'siblings', '[]', 'recorded_at'),
    ('record', 'invalid_at'), ('record', 'citations', '[]', 'at'),
    ('record', 'continuity', 'first_seen_at'), ('record', 'continuity', 'last_seen_at'),
    ('annotations', 'active', '[]', 'at'), ('annotations', 'active', '[]', 'citations', '[]', 'at'),
    ('annotations', 'stale', '[]', 'at'), ('annotations', 'stale', '[]', 'citations', '[]', 'at'),
    ('events', 'rows', '[]', 'created_at'),
    ('events', 'rows', '[]', 'metadata', 'added', '[]', 'at'),
    ('events', 'rows', '[]', 'metadata', 'citations', '[]', 'at'),
    ('delivered_queries', 'rows', '[]', 'created_at'),
    ('recall_returns', 'last_returned_by_recall'),
    ('occurrence', 'created_at'), ('occurrence', 'updated_at'),
    ('occurrence', 'corpus_date'),
    # Stored metadata: the times Daecore wrote into it.
    ('record', 'metadata', 'authors', '[]', 'at'), ('record', 'metadata', '_daecore_imported_at'),
    ('record', 'metadata', '_daecore_source_written_at'),
    ('record', 'metadata', 'continuity_provenance', 'first_seen_at'),
    ('record', 'metadata', 'continuity_provenance', 'last_seen_at'),
)


def shown_inspection(inspection: dict, local=None) -> dict:
    """Localize a copy, including the dates quoted in the continuity summary."""
    from daecore.memory.records.continuity_provenance import describe_continuity_provenance
    from daecore.time_utils import calendar, shown_times

    local = local or calendar()
    shown = shown_times(inspection, INSPECTION_TIMES, local)
    continuity = (inspection.get('record') or {}).get('continuity')
    if isinstance(continuity, dict) and continuity.get('summary'):
        shown['record']['continuity']['summary'] = describe_continuity_provenance(
            continuity, converted=bool(continuity.get('converted')), show=local.show)
    return shown


def _history_ids(payload):
    correction = (payload.get('read_facts') or {}).get('correction') or {}
    yield correction.get('current_id')
    yield correction.get('replaced_by')
    for history in (correction, payload.get('lineage') or {}):
        for event in history.get('events', ()):
            yield event['correction_id']
            yield from event['replaces']
            yield event.get('replacement')
        for decision in history.get('corrections_with_forgotten_predecessors', ()):
            yield decision['correction_id']
    retirement = payload.get('retirement') or {}
    yield retirement.get('current_id')
    yield retirement.get('correction_id')
    adoption = payload.get('adoption') or retirement.get('adoption') or {}
    yield adoption.get('event_id')
    yield adoption.get('memory_id')


def _references(payload):
    yield payload.get('id')
    yield from payload.get('expanded_bodies') or {}
    yield from _history_ids(payload)
    for note in (payload.get('annotations') or {}).get('active') or []:
        yield note.get('event_id')
        for citation in note.get('citations') or []:
            yield citation.get('target_id')
    for event in (payload.get('events') or {}).get('rows') or []:
        yield event.get('event_id')
        yield event.get('record_id')
    for sibling in (payload.get('context') or {}).get('siblings') or []:
        yield sibling.get('id')


def display_labels(payload):
    """Resolve collisions once across all sections, leaving unknown labels intact."""
    peers = []
    for text in dict.fromkeys(str(value) for value in _references(payload) if value):
        try:
            parse_canonical(text)
        except EvidenceIdentityError:
            continue
        peers.append(text)
    labels = dict(zip(peers, abbreviate_many(peers), strict=True))

    def shown(value):
        text = str(value) if value else ''
        return labels.get(text, text)

    return shown


def label_lines(item: dict) -> list[str]:
    if 'classification' not in item:
        return []
    state = item.get('classification')
    if state == 'unavailable':
        return ['- classification: unavailable (no classifier is staged)']
    if item.get('content_types') is None:
        reason = 'pending' if state == 'pending' else 'unknown (labels could not be read)'
        return [f'- classification: {reason}']
    return [f"- content_types: `{', '.join(item['content_types'])}` "
            f"(classifier=`{item.get('classifier_version')}`, tau=`{item.get('tau_version')}`)"]
