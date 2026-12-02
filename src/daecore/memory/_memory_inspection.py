"""The evidence one memory retains: its record, events, history and bodies."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from daecore.classifier.inputs import input_digest, memory_input
from daecore.classifier.labels import label_payload
from daecore.memory._inspection_contract import (
    DeliveryHistoryChanged,
    InvalidContinuation,
    delivery_cursor,
    events_cursor,
    require_cursor_reference,
)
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
from daecore.memory.records.origin_rights import (
    memory_date,
)
from daecore.memory.records.schema import MemoryRecord
from daecore.time_utils import format_time

_EVENTS_PAGE_MAX = 200
OWNED_ONLY_SECTIONS = ('lineage', 'bodies', 'code_references')
"""The sections only owned memory has. An imported memory's source owns its
history, liveness and upkeep, so none is fabricated for it; its notes, events
and deliveries are kept here as for any memory."""
OWNED_ONLY_NOTE = ('An imported memory has no lineage, bodies or code_references: the agent that wrote it keeps '
                   'it, so Daecore keeps no corrections, other wording or code checks for it.')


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
    events_limit: int
    events_offset: int
    delivered_limit: int
    delivery_page: dict
    first_page: bool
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
    # One indexed read serves the events page, the authorship and the watched files.
    events = store.subject_events_for_record(record.id)
    undone = store.undone_effects_for_record(record.id)
    creator = creation_attribution(events) if record.is_owned else None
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
        # A page of these details binds the published check they came from, whatever they say.
        payload['names_binding'] = names.round.binding() if names is not None else None
    payload['watched_files'] = _watched_files(store, record, events, undone) if tracked else []
    payload['read_state'] = [observation.memory_revision]
    payload['annotations'] = _annotations_payload(record)
    if record.is_owned and view.first_page:
        payload['recall_returns'] = store.recall_return_facts([record.id])[record.id]
    if view.first_page or view.delivery_page:
        payload['delivered_queries'] = _delivered_queries_payload(store, observation, view)
    payload.update(_owned_history(store, observation, read=read, view=view)
                   if record.is_owned else _mirrored_piece(store, record, read))
    return payload


# A memory's watched files shown, as many as the citations it may hold.
WATCHED_FILES_SHOWN = 32


def _watched_files(store, record: MemoryRecord, events, undone) -> list[str]:
    """The file paths and file names the published code name check tracks for the memory's current text: none
    until a check has captured this text whole, and a name only once its result was gathered under the text's
    current release. A dotted name that may as well be code is left out, as is a path no enabled project's root
    held when that check ran, which no check looks for. The names are read, never extracted again here, so a
    long text costs one indexed read."""
    from daecore.memory.name_state import assertion_basis

    basis = assertion_basis(record, events, undone)
    round_id = store.name_published_round()
    assertion = (record.id, basis.identity)
    if assertion not in store.name_round_assertions(round_id, [record.id]):
        return []
    files = {target.reference.value for target, result in store.name_round_names(round_id, [record.id]).get(assertion, ())
             if ('path' in target.reference.kinds or target.reference.kinds == {'filename'})
             and result.release == basis.release and result.state != 'set_aside'}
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


def _mirrored_piece(store, record: MemoryRecord, read) -> dict[str, Any]:
    """Where an imported memory sits in its file's accepted version, that version's hash, and the pieces either
    side of it.

    A memory that left its file and awaits withdrawal has no place, so it names only its file. A neighbour is
    one this read could itself show; one it could not is left out.
    """
    piece: dict[str, Any] = dict(read.imported_location(record))
    place = store.read_file_place(record.id)
    imported = (store.read_imported_file(place.source_id, place.path)
                if place is not None and place.words is not None else None)
    members = [member.record_id for member in imported.members] if imported is not None else []
    if record.id in members:
        index = members.index(record.id)
        piece.update(number=index + 1, count=len(members), file_hash=f'sha256:{imported.digest}')
        sides = {name: members[at] for at, name in ((index - 1, 'previous_id'), (index + 1, 'next_id'))
                 if 0 <= at < len(members)}
        shown = {other.id for other in store.peek_records(list(sides.values())) if read.admit(other)}
        piece.update({name: other for name, other in sides.items() if other in shown})
    return {'piece': piece} if piece else {}


def _owned_history(store, observation, *, read, view: MemoryView) -> dict[str, Any]:
    """What only owned memory has: retirement and its correction chain."""
    record = observation.record
    history = _retirement_sections(store, observation)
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


def _delivered_queries_payload(store, observation, view) -> dict[str, Any]:
    """The count alone, or each delivery in stable newest-first order."""
    memory_id = observation.record.id
    token = view.delivery_page
    require_cursor_reference(token, memory_id)
    try:
        total = store.query_occurrence_count_for_record(memory_id)
        if not view.reads('delivered_queries'):
            return {'total': total}
        # Keyset pages stay in place under new replies; the binding catches a change to this memory's own links.
        binding = ([observation.memory_revision, *store.delivery_revision(memory_id)]
                   if token or total > view.delivered_limit else [])
        if token and token['delivery_binding'] != binding:
            raise DeliveryHistoryChanged('delivery history changed; call inspect again without a cursor')
        rows, after = store.delivery_page(memory_id, limit=view.delivered_limit, after=token.get('delivery_after'))
    except InvalidContinuation:
        raise
    except Exception as exc:  # noqa: BLE001 -- a failed history read is explicitly unavailable
        if token:
            from daecore.memory.canonical.errors import MemoryStoreReadError

            raise MemoryStoreReadError('Delivery history could not be read. Retry this page.') from exc
        return {'unavailable': True}
    section = {'total': total, 'returned': len(rows), 'truncated': after is not None, 'rows': rows}
    if after is not None:
        section['continuation'] = delivery_cursor(memory_id, view.classifier_installed, after, binding)
    return section


__all__ = ['MemoryView', 'inspect_memory']
