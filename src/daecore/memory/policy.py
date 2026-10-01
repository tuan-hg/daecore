"""Shared generated-memory visibility policy helpers."""
from __future__ import annotations

from daecore.memory.records.lifecycle import Attention
from daecore.memory.records.schema import MemoryRecord


def canonical_selection_sql(consent: dict, *, current: bool = False, database: str = 'main',
                            alias: str = 'r'):
    """Native eligibility over one canonical record alias, before a query limit.

    ``alias`` names the record the predicate reads, so a query that compares
    two records applies the same rule to both instead of restating it.
    """
    import json

    from daecore.memory.consent import eligible_consent_keys

    if database not in ('main', 'canonical_memory'):
        raise ValueError('unknown canonical memory database')
    if not alias.isidentifier():
        raise ValueError('canonical record alias must be an identifier')
    keys = eligible_consent_keys(consent)
    predicate = f"{alias}.origin='authored'"
    parameters = ()
    if keys:
        predicate = (f"({alias}.origin='authored' OR ({alias}.origin='imported' AND "
                     f'({alias}.source_consent_key, {alias}.source_id) IN '
                     "(SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?))))")
        parameters = (json.dumps([(key, consent[key].get('source_id')) for key in keys]),)
    predicate += (f' AND NOT EXISTS (SELECT 1 FROM {database}.record_holds h '
                  f'WHERE h.record_id={alias}.id)')
    # A correction winner minted but not yet committed is not evidence.
    predicate += f' AND {alias}.pending_winner_for IS NULL'
    if current:
        predicate += f' AND {alias}.invalid_at IS NULL AND {alias}.superseded_by IS NULL'
    return predicate, parameters


def consented_source_ids(consent: dict) -> tuple[str, ...]:
    """Local document scopes, separate from the provider keys used to grant consent."""
    from daecore.memory.consent import eligible_consent_keys

    return tuple(consent[key]['source_id'] for key in eligible_consent_keys(consent))


def indexed_memory_selection(consent: dict, *, current: bool) -> tuple[str, tuple]:
    """Eligible memory ids in the canonical snapshot attached to an index read."""
    predicate, parameters = canonical_selection_sql(consent, current=current, database='canonical_memory')
    return f'SELECT r.id FROM canonical_memory.record_queries r WHERE {predicate}', parameters


def record_is_consented(record: MemoryRecord, consent: dict) -> bool:
    """Whether a reader under ``consent`` may see ``record``: owned memory
    always, imported memory while its source stays consented. The Python
    counterpart of :func:`canonical_selection_sql`'s consent clause; holds
    are the store's to apply."""
    from daecore.memory.consent import imported_record_is_eligible

    return imported_record_is_eligible(record, consent)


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
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record, consent):
        return 'source_consent_revoked'
    if (
        not include_dormant
        and record.attention_state(now) is Attention.DORMANT
    ):
        return 'dormant'
    return None
