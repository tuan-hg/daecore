"""Shared generated-memory visibility policy helpers."""
from __future__ import annotations

from daecore.memory.lifecycle import Attention
from daecore.memory.schema import MemoryRecord


def canonical_selection_sql(consent: dict, *, current: bool = False, database: str = 'main'):
    """Native eligibility over the canonical record alias r, before a query limit."""
    import json

    from daecore.sync.consent import eligible_consent_keys

    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical memory database')
    keys = eligible_consent_keys(consent)
    predicate = "r.origin='authored'"
    parameters = ()
    if keys:
        predicate = ("(r.origin='authored' OR (r.origin='imported' AND "
                     'r.source_consent_key IN (SELECT value FROM json_each(?))))')
        parameters = (json.dumps(keys),)
    predicate += f' AND NOT EXISTS (SELECT 1 FROM {database}.record_holds h WHERE h.record_id=r.id)'
    # An unfinished replacement is not evidence, including on historical reads.
    predicate += ' AND r.pending_winner_for IS NULL'
    if current:
        predicate += ' AND r.invalid_at IS NULL AND r.superseded_by IS NULL'
    return predicate, parameters


def may_earn_lifecycle_events(record: MemoryRecord) -> bool:
    """Whether ``record`` is an exact current owned revision.

    Only such revisions may receive current lifecycle events (delivery credit,
    reaffirmation, qualifying annotations, and tier changes). Mirrored content
    has no Daecore lifecycle, and a superseded revision's history is frozen
    on the revision that earned it.
    """

    return record.is_current and record.is_owned


def memory_context_filter_reason(
    record: MemoryRecord,
    *,
    include_dormant: bool = True,
    consent: dict | None = None,
    now=None,
) -> str | None:
    """Revalidate one hydrated memory before reactive agent context.

    Reactive search is lossless across attention states, so dormancy filters
    only when a proactive consumer explicitly excludes it
    (``include_dormant=False`` — unsolicited-delivery consumers pin this
    because dormancy gates proactive surfacing). Retired revisions stay hidden from
    current-state context unconditionally. This post-hydration check
    deliberately mirrors the index candidate predicate: canonical store state
    can advance before its projection does.
    """
    if not record.is_current:
        return 'retired_revision'
    from daecore.sync.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record, consent):
        return 'source_consent_revoked'
    if (
        not include_dormant
        and record.attention_state(now) is Attention.DORMANT
    ):
        return 'dormant'
    return None
