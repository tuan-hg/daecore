"""The evidence one memory retains: its record, events, lifecycle, history and bodies."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.classifier.inputs import input_digest, memory_input
from daecore.classifier.labels import label_payload
from daecore.memory._inspection_contract import events_cursor
from daecore.memory.citation_upkeep import citation_facts
from daecore.memory.correction_dates import first_recorded_at
from daecore.memory.correction_state import retirement_review
from daecore.memory.records.authorship import creation_attribution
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
from daecore.memory.records.origin_rights import (
    CONTENT_HASH_KEY,
    SOURCE_CONSENT_KEY,
    SOURCE_ID_KEY,
    SOURCE_PATH_KEY,
    memory_date,
    mirrored_location,
    mirrored_position,
)
from daecore.memory.records.schema import MemoryRecord
from daecore.time_utils import format_time

_EVENTS_PAGE_MAX = 200
OWNED_ONLY_SECTIONS = ('lineage', 'bodies', 'lifecycle_details', 'code_references')
"""The sections only owned memory has. An imported memory's source owns its
history, liveness and upkeep, so none is fabricated for it; its notes, events
and deliveries are kept here as for any memory."""
OWNED_ONLY_NOTE = ('An imported memory has no lineage, bodies, lifecycle_details or code_references: the agent '
                   'that wrote it keeps it, so Daecore keeps no corrections, other wording, lifecycle or code '
                   'checks for it.')


@dataclass(frozen=True, slots=True)
class MemoryView:
    """What one memory inspection shows, and as of when.

    ``sections`` names the sections read in full; None reads every one, as the
    CLI does. A section left out keeps only its count, which says whether it
    holds anything. With ``bodies_limit`` the other wording is read one page at
    a time: at most that many bodies, in id order after ``bodies_after``.
    """

    contract: str | None
    classifier_installed: bool
    now: datetime
    events_limit: int
    events_offset: int
    delivered_limit: int
    include_bodies: bool = False
    show: Callable | None = None
    lineage_after: int | str | None = None
    citations_factory: Callable | None = None
    names_factory: Callable | None = None
    sections: frozenset[str] | None = None
    bodies_after: str = ''
    bodies_limit: int | None = None

    def reads(self, section: str) -> bool:
        return self.sections is None or section in self.sections


def _time_text(value) -> str | None:
    return format_time(value) if value is not None else None


def inspect_memory(store, observation, view: MemoryView) -> dict[str, Any]:
    """One memory's retained evidence, read from ``store``, a single snapshot."""
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import record_is_consented
    from daecore.memory.read_facts import MemoryRead

    record = observation.record
    names = view.names_factory(store) if view.names_factory is not None else None
    # One indexed read serves the events page and detailed lifecycle history.
    # Recall uses materialized labels and does not read these events.
    events = store.subject_events_for_record(record.id)
    undone = store.undone_effects_for_record(record.id)
    state = None
    creator = None
    if record.is_owned:
        state = derive_lifecycle(created_at=record.created_at, events=events, undone=undone, now=view.now)
        stamp_lifecycle(record, state)
        creator = creation_attribution(events)
    payload: dict[str, Any] = {
        'kind': 'evidence_inspection',
        'id': record.id,
        'lane': 'owned_memory' if record.is_owned else 'mirrored_memory',
        'record': {
            **_record_payload(record, show=view.show),
            'memory_revision': observation.memory_revision,
            **(label_payload(store, input_digest(memory_input(record.content)), contract=view.contract)
               if view.classifier_installed else {}),
        },
        'events': _events_payload(store, events, record.id, view),
    }
    if creator is not None:
        payload['created_by'] = creator
    consent = consent_state()
    citations = view.citations_factory(store) if view.citations_factory is not None else None
    read = MemoryRead(store, citations=citations, names=names,
                      admit=lambda item: record_is_consented(item, consent))
    payload['read_facts'] = read.facts(observation)
    # A current memory's citations as the index last judged them, which `support` reads too; a retired
    # memory's as they read now.
    judged = zip(record.citations, read.citation_judgments(record, fresh=not record.is_current), strict=True)
    stated = {entry['edge_id']: facts for entry, judgment in judged
              if (facts := citation_facts(entry, judgment.status, judgment.moved_to))}
    if stated:
        payload['citation_facts'] = stated
    from daecore.memory.name_state import tracks_code_references

    tracked = tracks_code_references(record)
    if view.reads('code_references') and tracked:
        payload['code_references'] = read.names_details(record)
    payload['watched_files'] = _watched_files(store, record, events, undone) if tracked else []
    payload['read_state'] = [observation.memory_revision]
    payload['annotations'] = _annotations_payload(record)
    payload['delivered_queries'] = _delivered_queries_payload(
        store, record.id, limit=view.delivered_limit, rows=view.reads('delivered_queries'))
    payload.update(_owned_history(store, observation, read=read, state=state, view=view)
                   if record.is_owned else _mirrored_piece(store, record, read))
    return payload


# A memory's watched files shown, as many as the citations it may hold.
WATCHED_FILES_SHOWN = 32


def _watched_files(store, record: MemoryRecord, events, undone) -> list[str]:
    """The file paths and file names the code-name watch tracks for the memory's current text, as its last
    pass stored them: none until a pass has read this text. A dotted name that may as well be code is left
    out, as is a path no enabled project's root holds, which no check looks for. The names are read, never
    extracted again here, so a long text costs one indexed read. Without a readable workspace registry the
    enabled projects are unknown, so none is shown, and the memory stays inspectable."""
    from daecore.memory.name_round import assertion_targets
    from daecore.memory.name_state import assertion_basis, outside_every_root, root_parts
    from daecore.workspace.registry import load_registry_cached

    try:
        registry = load_registry_cached()
    except (OSError, ValueError):
        return []
    roots = root_parts(entry.root_path for entry in registry.workspaces if not entry.disabled)
    basis = assertion_basis(record, events, undone)
    stored = assertion_targets(store, [record.id], assertion_ids={record.id: basis.identity})
    files = {target.reference.value for target in stored.get((record.id, basis.identity), ())
             if ('path' in target.reference.kinds or target.reference.kinds == {'filename'})
             and not outside_every_root(target.reference, roots)}
    return sorted(files)[:WATCHED_FILES_SHOWN]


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
        'created_at': _time_text(record.created_at),
        # The earliest date corrections carried from the memories it replaced.
        'first_recorded_at': _time_text(first_recorded_at(record)) if record.created_at else None,
        'updated_at': _time_text(record.updated_at),
        'invalid_at': _time_text(record.invalid_at),
        'linked_memory_ids': list(record.linked_memory_ids),
        'provenance': dict(record.evidence),
        'citations': [dict(entry) for entry in record.citations],
        'metadata': {key: value for key, value in record.metadata.items()
                     if key != ANNOTATIONS_KEY},
        'continuity': _continuity_payload(record, show=show),
    }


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


def _annotations_payload(record: MemoryRecord) -> dict[str, Any]:
    """Every note in full: its ``note_id``, current ``revision``, text, and
    who last wrote it and when. A note keeps no earlier versions."""
    from daecore.memory.records.annotations import active_annotations

    active = active_annotations(record)
    return {'active': active, 'active_total': len(active)}


def _events_payload(store, events, memory_id: str, view: MemoryView) -> dict[str, Any]:
    """Typed events in durable append order, including received history, or their count alone."""
    rows = events if view.classifier_installed else [
        event for event in events if event.event_type not in {'classified', 'restamped'}
    ]
    if not view.reads('events'):
        return {'total': len(rows)}
    limit = max(1, min(int(view.events_limit), _EVENTS_PAGE_MAX))
    offset = max(0, int(view.events_offset))
    page = rows[offset:offset + limit]
    participation = store.timeline_participants(page)
    next_offset = offset + len(page)
    return {
        'total': len(rows),
        'returned': len(page),
        'rows': [{**event.to_dict(), **({'participant': participation[event.event_id]}
                                       if event.event_id in participation else {})} for event in page],
        'continuation': (
            events_cursor(memory_id, offset=next_offset, classifier_installed=view.classifier_installed)
            if next_offset < len(rows)
            else None
        ),
    }


# What makes two pieces parts of the same file as last imported: its source, that source's identity, its path and its bytes.
_SAME_FILE_KEYS = (SOURCE_CONSENT_KEY, SOURCE_ID_KEY, SOURCE_PATH_KEY, CONTENT_HASH_KEY)


def _file_identity(record: MemoryRecord) -> tuple:
    return tuple(record.metadata.get(key) for key in _SAME_FILE_KEYS)


def _mirrored_piece(store, record: MemoryRecord, read) -> dict[str, Any]:
    """Where an imported memory sits in its file, and the pieces either side of it.

    A neighbour is a piece of the same version of the file that this read
    could itself show. A position no such piece claims, or two claim, is left
    out rather than guessed.
    """
    piece: dict[str, Any] = dict(mirrored_location(record.metadata))
    position = mirrored_position(record.metadata)
    if position is not None:
        index, count = position
        piece.update(number=index + 1, count=count)
        file = _file_identity(record)
        sides = {at: name for at, name in ((index - 1, 'previous_id'), (index + 1, 'next_id')) if 0 <= at < count}
        if sides and all(isinstance(value, str) and value for value in file):
            claims: dict[int, list[str]] = {}
            for other in store.mirrored_pieces_at(*file, sides):
                at = mirrored_position(other.metadata)
                if (not other.is_owned and _file_identity(other) == file and at is not None and at[1] == count
                        and at[0] in sides and read.admit(other)):
                    claims.setdefault(at[0], []).append(other.id)
            piece.update({name: claims[at][0] for at, name in sides.items() if len(claims.get(at, ())) == 1})
    return {'piece': piece} if piece else {}


def _owned_history(store, observation, *, read, state, view: MemoryView) -> dict[str, Any]:
    """What only owned memory has: retirement, lifecycle and its correction chain."""
    record = observation.record
    history = _retirement_sections(store, observation)
    history['lifecycle'] = _lifecycle_payload(record, now=view.now, state=state)
    if 'retirement' in history and not _shows_successor(store, record, read):
        history['retirement'].pop('replaced_by', None)
    if view.lineage_after is not None:
        lineage = read.lineage(record, after=view.lineage_after)
        # Lineage pages stay valid while this memory and its relationships are unchanged.
        history['read_state'] = [observation.memory_revision, lineage.pop('membership')]
        history['lineage'] = lineage
    # Asked of the walk ``bodies`` reads, so the offer cannot differ from what it returns.
    if view.include_bodies:
        history.update(_chain_bodies(store, record, read, after=view.bodies_after, limit=view.bodies_limit))
        history['other_wording'] = bool(history['expanded_bodies'])
    else:
        history['other_wording'] = next(_chain_observations(store, record, read), None) is not None
    return history


def _retirement_sections(store, observation) -> dict[str, Any]:
    review = retirement_review(store, observation)
    if not observation.record.is_current:
        return {'retirement': review.facts}
    if review.facts.get('adoption') is not None:
        return {'adoption': review.facts['adoption']}
    return {}


def _shows_successor(store, record: MemoryRecord, read) -> bool:
    """Whether this read may show what replaced ``record`` as its replacement."""
    from daecore.memory.records.succession import successor_matches

    successor = store.observe_record(record.superseded_by) if record.superseded_by else None
    return (successor is not None and successor_matches(record, successor.record)
            and read.admit(successor.record) and not successor.record.pending_winner_for)


def _chain_observations(store, record: MemoryRecord, read, *, after: str = '', limit: int | None = None):
    """Every other memory in ``record``'s correction history this read may show.

    The chain is lineage's, so a step shows here exactly when lineage shows it.
    With ``limit``, only that many, in id order after ``after``.
    """
    identities = store.correction_chain(record.id)
    if limit is not None:
        identities = sorted(identity for identity in identities if identity > after)
    shown = 0
    for identity in identities:
        observed = store.observe_record(identity)
        if observed is not None and read.admit(observed.record):
            yield observed
            shown += 1
            if shown == limit:
                return


def _chain_bodies(store, record: MemoryRecord, read, *, after: str = '', limit: int | None = None) -> dict[str, Any]:
    """The exact wording of that history.

    Bodies stay exact for correction and audit diffing. The CLI reads them
    whole; the MCP adapter reads one page at a time by body identity.
    """
    related = list(_chain_observations(store, record, read, after=after, limit=limit))
    return {
        'expanded_bodies': {observed.record.id: observed.record.content for observed in related},
        'body_dates': {
            observed.record.id: memory_date(observed.record.origin, observed.record.created_at,
                                            observed.record.metadata)
            for observed in related
        },
        'memory_revisions': {observed.record.id: observed.memory_revision for observed in related},
    }


def _delivered_queries_payload(store, memory_id: str, *, limit: int, rows: bool = True) -> dict[str, Any]:
    """Bounded newest delivered queries plus their exact retained count, or the count alone.

    An occurrence proves the daemon completed its response write, not that
    the host received or used it. ``lifecycle_credit`` marks the top-ten
    links that earned a qualifying return event;
    a lower-ranked link is retained evidence without credit.
    """
    empty = {'total': 0, 'returned': 0, 'truncated': False, 'rows': []}
    reader = getattr(store, 'query_occurrences_for_record', None)
    if not callable(reader):
        return empty
    counter = getattr(store, 'query_occurrence_count_for_record', None)
    try:
        if not rows and callable(counter):
            return {'total': int(counter(memory_id))}
        found = reader(memory_id, limit=limit)
        total = int(counter(memory_id)) if callable(counter) else len(found)
    except Exception:  # noqa: BLE001 — inspection degrades, never breaks
        return {**empty, 'unavailable': True}
    return {
        'total': total,
        'returned': len(found),
        'truncated': total > len(found),
        'rows': found,
    }


def _lifecycle_payload(record: MemoryRecord, *, now, state) -> dict[str, Any] | None:
    """The derived lifecycle state with the exact evidence behind it.

    The record already reflects ``state``, including the effect of recorded undos.
    Use those same deadlines and the inspection clock for the displayed values. ``basis_event_*`` names
    the exact qualifying event the current deadline runs from, so the
    derivation is inspectable rather than asserted. Its fields keep their
    stored form, and its sentences name the fields that hold their times
    rather than repeating them, so every reader shows each time once.
    """
    if record.tier_mode is None:
        return None
    tier = record.effective_tier(now)
    attention = record.attention_state(now)
    return {
        'effective_tier': tier.value if tier else None,
        'attention': attention.value if attention else None,
        'dormant_at': _time_text(record.dormant_at),
        'auto_long_until': _time_text(record.auto_long_until),
        'basis_event_id': record.dormancy_basis_event_id,
        'basis_event_type': record.dormancy_basis_event_type,
        'basis_event_at': _time_text(record.dormancy_basis_event_at),
        'policy_id': record.lifecycle_policy_id,
        'credited_deliveries': state.credited_deliveries,
        'last_credited_at': _time_text(state.last_credited_at),
        'attention_reason': _attention_reason(attention),
        'tier_reason': _tier_reason(record, attention, now=now, state=state),
        'basis_reason': (
            'latest qualifying lifecycle anchor is '
            f'{record.dormancy_basis_event_type} (basis_event_at)'
        ),
    }


def _attention_reason(attention) -> str:
    if attention is None:
        return 'no owned-memory attention lifecycle applies'
    if attention.value == 'active':
        return 'active: inspection time is before the stored dormancy boundary (dormant_at)'
    return 'dormant: inspection time is on or after the stored dormancy boundary (dormant_at)'


def _tier_reason(record: MemoryRecord, attention, *, now, state) -> str:
    if record.auto_long_until is not None and now < record.auto_long_until:
        return 'long-term automatically through auto_long_until, from recurring delivery evidence'
    if attention is not None and attention.value == 'dormant':
        return ('short-term automatically; dormant, so the next qualifying event '
                'opens a new active period and promotion evidence starts again')
    return ('short-term automatically; credited on '
            f'{state.active_period_credited_days} distinct UTC day(s) in the '
            f'current active period, {AUTO_PROMOTION_DISTINCT_DATES} promote')


__all__ = ['MemoryView', 'inspect_memory']
