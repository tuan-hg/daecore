"""Turning another device's native memory into this installation's own memory.

A continuity transfer moves one installation's memory to a new device. Its
Daecore-owned ``mem_`` records keep their identity and history exactly. Its
Claude, Codex, and other native ``imp_`` records do not travel as source-owned
mirrors: they have no source, no consent grant, and no watcher on the new
machine, so they would be evidence nobody could correct. Instead each one
becomes an ordinary owned ``mem_`` record, derived from its exact body through
the existing :func:`memory_id` authority, and from then on it behaves like any
memory the operator wrote: annotate, supersede, merge, tier, reaffirm, go
dormant, and finally forget.

Because owned identity is content-derived, several native records -- and
sometimes an owned record the source already had -- collapse onto one target.
This module owns the deterministic rules for that collapse: which body is
canonical, how provenance, active-note limits and historical/wording summaries
combine, and which events remain true afterwards.
Every rule here is a pure function of the source snapshot and receive-request
identity. Retrying one request therefore reproduces its manifest while a later
transfer remains a distinct lifecycle occurrence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from daecore.memory.schema import parse_time
from daecore.transfer.contracts import MAX_MEMBER_BYTES, TransferRefusal

CONVERTED_CREATION_DOMAIN = 'daecore.transfer.converted-creation.v1'
"""Domain for the one owned creation event each converted memory receives."""

ABSORBED_NATIVE_DOMAIN = 'daecore.transfer.absorbed-native.v1'
"""Domain for the non-qualifying event an owned record gets when it absorbs history."""

CONTINUITY_NATIVE_RECORDS_KEY = 'continuity_native_records'
"""Request-local native-row count carried by a synthesized transfer event."""

MERGE_REFUSAL_CODE = 'continuity_merge_unrepresentable'

# A combined record must still fit one wire member with room for its schema,
# identities, and timestamps. Checked while the merge is being built so an
# unrepresentable combination is a named, actionable refusal rather than a
# size error discovered late in packing.
MEMBER_HEADROOM_BYTES = 64 * 1024
MAX_COMBINED_MEMBER_BYTES = MAX_MEMBER_BYTES - MEMBER_HEADROOM_BYTES


def sort_key(when: datetime, identity: str) -> str:
    """Fixed-width chronological key; ISO text sorts wrong across precisions."""
    return when.astimezone(UTC).strftime('%Y%m%d%H%M%S%f') + '\x00' + identity


def native_target_id(content: str) -> str:
    """The owned identity one native body becomes, through the sole authority."""
    from daecore.memory.schema import memory_id

    return memory_id(content)


def converted_creation_event_id(
    request_id: str,
    target_id: str,
    native_records: int,
) -> str:
    """Stable identity for this request's synthesized creation occurrence."""

    from daecore.evidence_identity import EvidenceKind, derive

    return derive(
        EvidenceKind.EVENT,
        f'{CONVERTED_CREATION_DOMAIN}\n{request_id}\n{target_id}\n'
        f'{int(native_records)}',
    )


def absorbed_native_event_id(
    request_id: str,
    target_id: str,
    native_records: int,
) -> str:
    """One identity per absorption, not per absorbing record.

    An owned memory can absorb native duplicates on every move it makes. The
    receive-request identity separates those transfer occurrences without
    assuming that a new device has the same native sources or paths. The
    target and request-local native-record count bind the event to the exact
    absorption. A retry reproduces the identity exactly. Source identities do
    not travel merely to prove an accounting value.
    """
    from daecore.evidence_identity import EvidenceKind, derive

    framed = '\n'.join([
        ABSORBED_NATIVE_DOMAIN,
        request_id,
        target_id,
        str(int(native_records)),
    ])
    return derive(EvidenceKind.EVENT, framed)


def _merge_refusal(subject_id: str, reason: str) -> TransferRefusal:
    """A combination bounded metadata cannot hold, named by a source identity.

    ``subject_id`` exists on the source -- the owned record that absorbs, or
    the native record whose body wins -- so the repair opens something the
    operator can actually look at there.
    """
    return TransferRefusal(
        MERGE_REFUSAL_CODE,
        f'memory {subject_id}: {reason}',
        repair=f'daecore search --inspect {subject_id} --include-bodies',
    )


# ---------------------------------------------------------------------------
# Which memory events may cross, and what they mean afterwards
# ---------------------------------------------------------------------------


def transferable_native_event_types() -> frozenset[str]:
    """Event types a mirrored record may legitimately carry.

    A mirror earns no lifecycle credit, so a native record holding a delivery,
    reaffirmation, tier change, supersession, or correction event is a source
    the destination cannot interpret honestly. Those refuse rather than being
    silently reinterpreted as owned lifecycle history.
    """
    from daecore.memory.schema import MemoryEventType

    return frozenset({
        MemoryEventType.ANNOTATED.value,
        MemoryEventType.ANNOTATION_EDITED.value,
        MemoryEventType.ANNOTATION_WITHDRAWN.value,
        MemoryEventType.SOURCE_WITHDRAWN.value,
    })


def _native_local_event_types() -> frozenset[str]:
    """Legitimate source custody and classification events that stay local."""
    from daecore.memory.schema import MemoryEventType

    return frozenset({
        MemoryEventType.HOLD_CREATED.value,
        MemoryEventType.HOLD_RELEASED.value,
        MemoryEventType.HOLD_REVALIDATION_FAILED.value,
        MemoryEventType.RESTAMPED.value,
        MemoryEventType.CLASSIFIED.value,
    })


def _owned_state_event_types() -> frozenset[str]:
    """Event types an owned record carries across a continuity transfer.

    The split is between what the events say ABOUT THE MEMORY and what they
    say about the machine that held it. Creation, correction, annotation,
    citation and an explicit tier pin establish the record's state, so a
    destination needs them to answer what the store held and when. Delivery,
    reaffirmation, near-duplicate suppression and classifier stamps are facts
    about that installation having served or scored the body; replaying them
    here would claim usage this machine never gave. Integrity holds are local
    custody state, and a held row refuses the whole read anyway.
    """
    from daecore.memory.schema import MemoryEventType

    return frozenset({
        MemoryEventType.CREATED.value,
        MemoryEventType.SUPERSEDED.value,
        MemoryEventType.CORRECTION_REVERTED.value,
        MemoryEventType.ANNOTATED.value,
        MemoryEventType.ANNOTATION_EDITED.value,
        MemoryEventType.ANNOTATION_WITHDRAWN.value,
        MemoryEventType.CITATIONS_CHANGED.value,
        MemoryEventType.TIER_MODE_CHANGED.value,
        MemoryEventType.SOURCE_WITHDRAWN.value,
        MemoryEventType.ARRIVED.value,
    })


def owned_event_transfers(event: Any) -> bool:
    """Carry state, including native absorption provenance, without usage credit."""
    from daecore.memory.schema import MemoryEventType

    if event.event_type.value in _owned_state_event_types():
        return True
    # This existing REINFORCED producer records an identity collapse, not a
    # duplicate write or a delivery. Dropping it loses provenance on the next
    # transfer even though the record still retains the accumulated count.
    metadata = event.metadata or {}
    native_count = metadata.get(CONTINUITY_NATIVE_RECORDS_KEY)
    return (
        event.event_type is MemoryEventType.REINFORCED
        and metadata.get('lifecycle_credit') is False
        and type(native_count) is int and native_count > 0
    )


# Event-metadata attribution that names a runtime rather than an author. The
# session handle identifies a conversation on a machine that does not exist
# here; the client and model are durable provenance about who wrote the memory
# and travel with it.
HOST_EVENT_ATTRIBUTION = frozenset({'session'})


def owned_event_metadata(event: Any) -> dict[str, Any]:
    """One owned event's metadata with the host-local handles emptied.

    Emptied rather than removed: an annotation delta and a citation delta are
    validated against an EXACT key set, so dropping a declared field makes the
    event unreplayable. A null attribution is already the declared way to say
    "not known here" — the same way ``client`` and ``model`` say it — and it
    keeps one shape for an event whichever machine is reading it.
    """
    from daecore.memory.schema import MemoryEventType

    carried = dict(event.metadata or {})
    for key in HOST_EVENT_ATTRIBUTION & carried.keys():
        carried[key] = None
    if event.event_type in {MemoryEventType.CREATED, MemoryEventType.ARRIVED}:
        # These instants describe prior installations. Preserve them for
        # history, but only this destination's new arrival anchors dormancy.
        carried['lifecycle_credit'] = False
    return carried


def lifecycle_input_event_types() -> frozenset[str]:
    """The travelling events ``derive_lifecycle`` actually acts on.

    Creation and receipt carry the initial tier mode; an explicit pin is state,
    not usage. Every other event the derivation reads -- a credited delivery, a
    reaffirmation -- is a fact about the sending installation and stays there,
    which is exactly why earned auto-long does not survive the move.
    """
    from daecore.memory.schema import MemoryEventType

    return frozenset({
        MemoryEventType.CREATED.value,
        MemoryEventType.ARRIVED.value,
        MemoryEventType.TIER_MODE_CHANGED.value,
    })


def arrival_is_due(origin: str | None) -> bool:
    """Whether the destination records receipt of this owned record.

    Arrival is a fact for every owned record, including retained inactive
    records. The destination separately grants lifecycle credit only to a
    current record. Sender receipt verification uses this same membership rule.
    """
    from daecore.memory.coordinates import Governance, governance

    return origin is not None and governance(origin) is Governance.OWNED


def classify_native_event(event_type: str, record_id: str) -> str:
    """Return ``'drop'``, ``'keep'``, or raise for an event that cannot convert."""
    from daecore.memory.schema import MemoryEventType

    if event_type in _native_local_event_types():
        return 'drop'
    if event_type == MemoryEventType.CREATED.value:
        # Import and refresh both write CREATED. Under owned ownership each one
        # would be a qualifying anchor, so a record that merely re-synced often
        # would look freshly used. They are condensed into first/last seen
        # provenance and replaced by exactly one owned creation event.
        return 'drop'
    if event_type in transferable_native_event_types():
        return 'keep'
    raise TransferRefusal(
        'source_state_inconsistent',
        f'native record {record_id} carries an owned lifecycle event '
        f'({event_type}) that mirrored memory cannot earn',
        repair='daecore doctor --verbose',
    )


def native_event_metadata(event: Any) -> dict[str, Any]:
    """What one converted native event may still say.

    A mirror's events describe the old machine: the file the record came from,
    the consent key that granted it, the reconciliation epoch that observed it.
    None of that is authority or even meaning on the new device, so only the
    closed annotation shape survives -- a note is the operator's own evidence
    about the body, and the chain of events that created, edited, and
    withdrew it must still replay to the notes denormalized on the record.
    """
    from daecore.memory.schema import MemoryEventType

    if event.event_type in (
        MemoryEventType.ANNOTATED,
        MemoryEventType.ANNOTATION_EDITED,
        MemoryEventType.ANNOTATION_WITHDRAWN,
    ):
        return dict(event.metadata or {})
    return {}


# ---------------------------------------------------------------------------
# Pass-one accumulation
# ---------------------------------------------------------------------------


@dataclass
class NativeTarget:
    """Everything one owned identity accumulates from the native records on it."""

    target_id: str
    kinds: set[str] = field(default_factory=set)
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    invalid_at: datetime | None = None
    any_current: bool = False
    count: int = 0
    winner_key: tuple[int, str, str] | None = None
    winner_id: str = ''
    # Decided after pass one: an owned record with this identity already
    # exists on the source, so the natives fold onto it instead of minting.
    owned_canonical: bool = False

    def observe(self, *, record: Any, kind: str) -> None:
        self.count += 1
        if kind:
            self.kinds.add(kind)
        created = record.created_at
        updated = record.updated_at
        self.first_seen = created if self.first_seen is None else min(self.first_seen, created)
        self.last_seen = updated if self.last_seen is None else max(self.last_seen, updated)
        if record.is_current:
            self.any_current = True
        elif record.invalid_at is not None:
            self.invalid_at = (
                record.invalid_at
                if self.invalid_at is None
                else max(self.invalid_at, record.invalid_at)
            )
        # A current body is preferred over a withdrawn one, then the earliest
        # record, then its exact source identity. Insertion order never decides.
        key = (0 if record.is_current else 1, sort_key(created, ''), record.id)
        if self.winner_key is None or key < self.winner_key:
            self.winner_key = key
            self.winner_id = record.id

    def provenance(self) -> dict[str, Any]:
        from daecore.memory.continuity_provenance import CONTINUITY_PROVENANCE_SCHEMA
        from daecore.time_utils import format_time

        assert self.first_seen is not None and self.last_seen is not None
        return {
            'schema_version': CONTINUITY_PROVENANCE_SCHEMA,
            'kinds': sorted(self.kinds),
            'first_seen_at': format_time(self.first_seen),
            'last_seen_at': format_time(max(self.last_seen, self.first_seen)),
            'combined': int(self.count),
        }


# ---------------------------------------------------------------------------
# Combining bodies, provenance, and notes
# ---------------------------------------------------------------------------


def _combined_annotations(
    canonical_body: str,
    canonical_metadata: dict[str, Any],
    contributors: list[dict[str, Any]],
    *,
    preserve_canonical: bool = False,
) -> tuple[list[Any], list[Any]]:
    """Combine active notes losslessly and keep the bounded historical summary.

    A note explains a specific body. When a contributor's wording differs from
    the canonical body, its live notes move to the stale archive -- the same
    rule native re-sync already applies when a source rewrites its text -- so
    the note stays auditable without silently qualifying words nobody
    annotated.
    """
    from daecore.memory.schema import (
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
        ANNOTATIONS_STORED_CAP,
    )

    canonical_live = [
        dict(item) for item in (canonical_metadata.get(ANNOTATIONS_KEY) or [])
    ]
    canonical_stale = [
        dict(item) for item in (canonical_metadata.get(ANNOTATIONS_STALE_KEY) or [])
    ]
    incoming_live: list[dict[str, Any]] = []
    incoming_stale: list[dict[str, Any]] = []
    ordered_contributors = sorted(
        contributors,
        key=_payload_order,
    )
    for payload in ordered_contributors:
        metadata = payload.get('metadata') or {}
        same_body = str(payload.get('content') or '') == canonical_body
        for item in metadata.get(ANNOTATIONS_KEY) or []:
            (incoming_live if same_body else incoming_stale).append(dict(item))
        for item in metadata.get(ANNOTATIONS_STALE_KEY) or []:
            incoming_stale.append(dict(item))
    for notes in (incoming_live, incoming_stale):
        notes.sort(key=lambda item: _payload_order(item, time_key='at', id_key='event_id'))
    seen: set[str] = set()
    for notes in (
        canonical_live,
        canonical_stale,
        incoming_live,
        incoming_stale,
    ):
        for item in notes:
            event_id = str(item.get('event_id'))
            if event_id in seen:
                # Event identities are minted per occurrence, so two records
                # cannot legitimately share one. A store that produced this is
                # inconsistent, not a merge the operator can consolidate.
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'note event {event_id} is denormalized onto more than one '
                    'native memory that combines onto a single identity',
                    repair='daecore doctor --verbose',
                )
            seen.add(event_id)
    if preserve_canonical:
        # A native duplicate may enrich owned memory, but it must never evict a
        # note already attached to that owned record. The stale archive keeps
        # its history bound; the active set is a ceiling, never a queue.
        live = canonical_live + incoming_live
        stale_room = max(0, ANNOTATIONS_STORED_CAP - len(canonical_stale))
        stale = canonical_stale + (incoming_stale[-stale_room:] if stale_room else [])
    else:
        # A native-only collapse has no pre-existing owned record to protect.
        live = sorted(
            [*canonical_live, *incoming_live],
            key=lambda item: _payload_order(item, time_key='at', id_key='event_id'),
        )
        stale = sorted(
            [*canonical_stale, *incoming_stale],
            key=lambda item: _payload_order(item, time_key='at', id_key='event_id'),
        )[-ANNOTATIONS_STORED_CAP:]
    if len(live) > ANNOTATIONS_STORED_CAP:
        # An active note is never evicted to make a collision fit: the
        # operator withdraws notes deliberately, then moves again.
        raise TransferRefusal(
            'source_state_inconsistent',
            f'combining these native memories would carry {len(live)} active notes onto '
            f'one owned memory, above the {ANNOTATIONS_STORED_CAP}-note ceiling; withdraw notes '
            'on the source before transferring',
            repair='daecore doctor --verbose',
        )
    return live, stale


def _combined_phrasings(
    canonical_body: str,
    canonical_metadata: dict[str, Any],
    contributors: list[dict[str, Any]],
    *,
    preserve_canonical: bool = False,
) -> list[str]:
    """Fold distinct secondary wordings through the ordinary bounded FIFO."""
    from daecore.memory.schema import ALTERNATE_PHRASINGS_CAP, ALTERNATE_PHRASINGS_KEY

    phrasings = [
        str(item) for item in (canonical_metadata.get(ALTERNATE_PHRASINGS_KEY) or [])
    ]
    seen = {canonical_body, *phrasings}
    incoming: list[str] = []
    for payload in sorted(
        contributors,
        key=_payload_order,
    ):
        body = str(payload.get('content') or '')
        if body not in seen:
            seen.add(body)
            incoming.append(body)
    if preserve_canonical:
        room = max(0, ALTERNATE_PHRASINGS_CAP - len(phrasings))
        return phrasings + (incoming[-room:] if room else [])
    # Near-duplicate remember uses the same FIFO cap. Keeping the newest
    # secondary wordings makes transfer converge with the live writer instead
    # of refusing a valid record already at its cap.
    return [*phrasings, *incoming][-ALTERNATE_PHRASINGS_CAP:]


def _combined_links(payloads: list[dict[str, Any]]) -> list[str]:
    links: list[str] = []
    for payload in payloads:
        for link in payload.get('linked_memory_ids') or []:
            if link not in links:
                links.append(str(link))
    return links


def normalize_links(links: Any, *, owner_id: str) -> list[str]:
    """Collapse links that identity conversion made duplicate or self-referential.

    Two links to different native records become one link when those records
    share a body, and a link to a native record that folded onto this identity
    becomes a link to itself. Both are meaningless, so both are removed after
    the graph is re-keyed rather than published as a broken shape.
    """
    out: list[str] = []
    for link in links or []:
        value = str(link)
        if value != owner_id and value not in out:
            out.append(value)
    return out


def _require_representable(payload: dict[str, Any], subject_id: str) -> None:
    from daecore.transfer.members import MEMBER_RECORD, member_line

    size = len(member_line(MEMBER_RECORD, payload))
    if size > MAX_COMBINED_MEMBER_BYTES:
        raise _merge_refusal(
            subject_id,
            f'the combined record is {size} bytes and exceeds the '
            f'{MAX_COMBINED_MEMBER_BYTES}-byte transfer limit; remove the duplicate '
            'entries from the native source files, run `daecore sync`, then export again',
        )


# ---------------------------------------------------------------------------
# Building the published records
# ---------------------------------------------------------------------------


def build_converted_record(
    target: NativeTarget,
    *,
    winner: dict[str, Any],
    contributors: list[dict[str, Any]],
    request_id: str,
) -> dict[str, Any]:
    """One native group becomes one owned record with materialized lifecycle.

    Source creation and update dates are preserved. This conversion's creation
    event carries no lifecycle credit; the destination's arrival anchors its
    local lifecycle only when the record is current. Native state events remain
    history and cannot become evidence of local usage.

    Metadata is built from an explicit allowed set. Everything the native
    import wrote -- paths, parser state, content hashes, consent keys, source
    identities -- describes the old machine and is dropped by construction
    rather than by subtraction.
    """
    from daecore.memory.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        CONTINUITY_TRANSFER_SUBTYPE,
    )
    from daecore.memory.coordinates import Origin
    from daecore.memory.lifecycle import materialize_lifecycle
    from daecore.memory.schema import (
        ALTERNATE_PHRASINGS_KEY,
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
        MemoryEvent,
        MemoryRecord,
    )
    from daecore.memory.validation import validate_record

    body = str(winner['content'])
    subject_id = str(winner['id'])
    others = [payload for payload in contributors if payload is not winner]
    live, stale = _combined_annotations(body, winner.get('metadata') or {}, others)
    phrasings = _combined_phrasings(body, winner.get('metadata') or {}, others)
    metadata: dict[str, Any] = {CONTINUITY_PROVENANCE_KEY: target.provenance()}
    for key, value in (
        (ANNOTATIONS_KEY, live),
        (ANNOTATIONS_STALE_KEY, stale),
        (ALTERNATE_PHRASINGS_KEY, phrasings),
    ):
        if value:
            metadata[key] = value

    assert target.first_seen is not None and target.last_seen is not None
    record = MemoryRecord(
        id=target.target_id,
        incarnation_id=str(winner['incarnation_id']),
        content=body,
        origin=Origin.AUTHORED,
        origin_subtype=CONTINUITY_TRANSFER_SUBTYPE,
        content_types=list(winner['content_types']),
        created_at=target.first_seen,
        updated_at=max(target.last_seen, target.first_seen),
        invalid_at=None if target.any_current else target.invalid_at,
        linked_memory_ids=_combined_links(contributors),
        evidence={},
        superseded_by=None,
        metadata=metadata,
        facet_posteriors=winner.get('facet_posteriors'),
        classifier_version=winner.get('classifier_version'),
        tau_version=winner.get('tau_version'),
        declared_types=None,
        workspace_id=None,
        # Converted mirrors have no corroboration to carry: the count is a
        # reaffirmation signal owned memory earns, and an import never earns
        # it. A genuinely owned record keeps its own count through the
        # verbatim payload path instead.
        corroboration_count=1,
        correction_revision_identity=None,
    )
    creation = MemoryEvent.from_dict(
        converted_creation_event(target, request_id=request_id)
    )
    materialize_lifecycle(
        record,
        events=[creation],
        now=max(record.created_at, record.updated_at),
    )
    try:
        validate_record(record)
    except (TypeError, ValueError) as exc:
        raise _merge_refusal(
            subject_id,
            f'the converted record cannot satisfy the current memory contract: {exc}',
        ) from exc
    payload = record.to_dict()
    _require_representable(payload, subject_id)
    return payload


def merge_native_into_owned(
    owned: dict[str, Any],
    target: NativeTarget,
    *,
    contributors: list[dict[str, Any]],
) -> dict[str, Any]:
    """An owned record the source already had absorbs the native duplicates.

    Its identity, body, lifecycle, correction history, and authorship chain are
    untouched: the source already owned this exact statement. Only the
    descriptive provenance and the notes and wordings the native copies carried
    are added, so nothing the operator wrote is lost by the collapse.
    Provenance an earlier move already attached is folded, not replaced, so the
    earliest sighting and the running total survive every hop.
    """
    from daecore.memory.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        combine_continuity_provenance,
        validate_continuity_provenance,
    )
    from daecore.memory.schema import (
        ALTERNATE_PHRASINGS_KEY,
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
        MemoryRecord,
    )
    from daecore.memory.validation import validate_record

    subject_id = str(owned['id'])
    body = str(owned['content'])
    metadata = dict(owned.get('metadata') or {})
    live, stale = _combined_annotations(
        body,
        metadata,
        contributors,
        preserve_canonical=True,
    )
    phrasings = _combined_phrasings(
        body,
        metadata,
        contributors,
        preserve_canonical=True,
    )
    existing = metadata.get(CONTINUITY_PROVENANCE_KEY)
    try:
        added = validate_continuity_provenance(target.provenance())
        provenance = (
            added if existing is None
            else combine_continuity_provenance(existing, added)
        )
    except (TypeError, ValueError) as exc:
        raise _merge_refusal(subject_id, f'its continuity provenance cannot combine: {exc}') from exc
    metadata[CONTINUITY_PROVENANCE_KEY] = provenance
    for key, value in (
        (ANNOTATIONS_KEY, live),
        (ANNOTATIONS_STALE_KEY, stale),
        (ALTERNATE_PHRASINGS_KEY, phrasings),
    ):
        if value:
            metadata[key] = value
        else:
            metadata.pop(key, None)
    merged = dict(owned)
    merged['metadata'] = metadata
    merged['linked_memory_ids'] = _combined_links([owned, *contributors])
    try:
        record = MemoryRecord.from_dict(merged)
        validate_record(record)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise _merge_refusal(
            subject_id,
            f'the combined record cannot satisfy the current memory contract: {exc}',
        ) from exc
    payload = record.to_dict()
    _require_representable(payload, subject_id)
    return payload


def converted_creation_event(
    target: NativeTarget,
    *,
    request_id: str,
) -> dict[str, Any]:
    """The single owned creation event one converted memory is anchored on."""
    from daecore.memory.schema import MemoryEvent, MemoryEventType

    assert target.first_seen is not None
    return MemoryEvent(
        record_id=target.target_id,
        event_type=MemoryEventType.CREATED,
        created_at=target.first_seen,
        reason='native memory from a previous device became owned memory',
        metadata={CONTINUITY_NATIVE_RECORDS_KEY: int(target.count), 'lifecycle_credit': False},
        event_id=converted_creation_event_id(
            request_id,
            target.target_id,
            target.count,
        ),
    ).to_dict()


def absorbed_native_event(
    target: NativeTarget,
    *,
    request_id: str,
    occurred_at: datetime,
) -> dict[str, Any]:
    """A non-qualifying note that an owned record absorbed native duplicates.

    ``REINFORCED`` is the existing audit event for "the same insight arrived
    again without earning lifecycle credit". Transfer reuses it rather than
    inventing a second vocabulary, and states the absence of credit explicitly.
    It is written for every absorbing record, including a superseded one, so
    the provenance a merge added is never metadata nothing explains; carrying
    no credit, it cannot revive or re-anchor anything.
    """
    from daecore.memory.schema import MemoryEvent, MemoryEventType

    return MemoryEvent(
        record_id=target.target_id,
        event_type=MemoryEventType.REINFORCED,
        created_at=occurred_at,
        reason='native memory from a previous device matched this owned memory',
        metadata={
            'lifecycle_credit': False,
            CONTINUITY_NATIVE_RECORDS_KEY: int(target.count),
        },
        event_id=absorbed_native_event_id(
            request_id,
            target.target_id,
            target.count,
        ),
    ).to_dict()


__all__ = [
    'EdgeRekeyMap',
    'ABSORBED_NATIVE_DOMAIN',
    'CONVERTED_CREATION_DOMAIN',
    'CONTINUITY_NATIVE_RECORDS_KEY',
    'HOST_EVENT_ATTRIBUTION',
    'MAX_COMBINED_MEMBER_BYTES',
    'MERGE_REFUSAL_CODE',
    'NativeTarget',
    'absorbed_native_event',
    'arrival_is_due',
    'lifecycle_input_event_types',
    'absorbed_native_event_id',
    'build_converted_record',
    'classify_native_event',
    'converted_creation_event',
    'converted_creation_event_id',
    'merge_native_into_owned',
    'native_event_metadata',
    'native_target_id',
    'owned_event_metadata',
    'normalize_links',
    'rekey_citation_entries',
    'rekey_event_citations',
    'rekey_record_citations',
    'sort_key',
    'transferable_native_event_types',
    'owned_event_transfers',
]


def _payload_order(payload: dict[str, Any], *, time_key: str = 'created_at', id_key: str = 'id') -> str:
    """Order retained facts without inventing missing dates or identifiers."""
    try:
        stamp, identity = payload[time_key], payload[id_key]
        if not isinstance(stamp, str) or not stamp.strip() or not isinstance(identity, str) or not identity.strip():
            raise ValueError('missing date or identity')
        return sort_key(parse_time(stamp), identity)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'cannot order transferred history without valid {time_key} and {id_key}; '
            'the source dates and identities were preserved',
            repair='daecore doctor --verbose',
        ) from exc


def rekey_citation_entries(
    entries: Any,
    *,
    mapping: dict[str, str],
    bindings: dict[str, dict[str, str]],
    edge_for: Any,
) -> tuple[Any, dict[str, str]]:
    """Re-bind citation entries whose target becomes converted owned memory.

    A citation binds its target by incarnation and content revision, and
    its edge identity derives from that binding, so a target that takes a
    new identity on the destination needs a new binding and a new edge.
    ``edge_for(target, source_quote, target_quote)`` mints the edge for the
    citing source. Every other entry passes through untouched. Returns the
    entries and the old-to-new edge map for bare edge references; the
    caller merges maps through :class:`EdgeRekeyMap`, which refuses a map
    under which two citations would become one.
    """
    if not isinstance(entries, list) or not mapping:
        return entries, {}
    from daecore.memory.citations import CitationTarget

    rewritten: list[Any] = []
    edge_map: dict[str, str] = {}
    for entry in entries:
        target_id = entry.get('target_id') if isinstance(entry, dict) else None
        converted = mapping.get(target_id) if isinstance(target_id, str) else None
        binding = bindings.get(converted) if converted is not None else None
        if binding is None:
            rewritten.append(entry)
            continue
        target = CitationTarget(id=converted, content='', binding=dict(binding))
        edge_id = edge_for(target, entry.get('source_quote'), entry.get('target_quote'))
        if isinstance(entry.get('edge_id'), str):
            edge_map[entry['edge_id']] = edge_id
        rewritten.append({
            **entry, 'edge_id': edge_id, 'target_id': converted, 'target_binding': dict(binding),
        })
    return rewritten, edge_map


class EdgeRekeyMap:
    """The old-to-new edge map of one snapshot, kept one-to-one.

    An edge identity is unique per citing memory, so two of them mapping
    onto one converted edge means two citations of targets that become the
    same memory on the destination, with the same quotes. No record may
    carry that edge twice, and a history holding both could not replay to
    the set it materializes once one of them is removed. The sender refuses
    before anything ships and names the pair; nothing on the source is
    invalid, so the operator retracts one there and moves again.
    """

    def __init__(self) -> None:
        self.forward: dict[str, str] = {}
        self._by_new: dict[str, str] = {}

    def extend(self, found: dict[str, str], *, subject: str) -> None:
        for old, new in found.items():
            other = self._by_new.get(new)
            if other is not None and other != old:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'{subject} carries two citations that become one once their targets '
                    f'are converted ({other}, {old}); remove one on the source '
                    '(update_citations for a body, an annotate_memory edit for a note), or '
                    'supersede the memory when the pair only remains in its history, then '
                    'transfer again',
                )
            self._by_new[new] = old
            self.forward[old] = new


def _note_edge_for(annotation_event_id: object, revision: object):
    from daecore.evidence_identity import (
        EvidenceIdentityError,
        EvidenceKind,
        require_canonical_kind,
    )
    from daecore.memory.citations import note_edge_identity
    from daecore.memory.schema import is_revision_token

    def rekey(target, source_quote, target_quote):
        # Held payloads may pass through unchanged. Validate the identity only
        # when a converted target requires us to mint a replacement edge.
        try:
            require_canonical_kind(annotation_event_id, EvidenceKind.EVENT, operation='transfer note citation')
        except EvidenceIdentityError as exc:
            raise TransferRefusal('source_state_inconsistent',
                                  'a note citation cannot be converted without its canonical annotation event id') from exc
        if not is_revision_token(revision):
            raise TransferRefusal('source_state_inconsistent',
                                  'a note citation cannot be converted without its valid note revision')
        return note_edge_identity(
            annotation_event_id=annotation_event_id, revision=revision, target=target,
            source_quote=source_quote, target_quote=target_quote,
        )

    return rekey


def _rekey_note_entries(
    notes: Any,
    *,
    mapping: dict[str, str],
    bindings: dict[str, dict[str, str]],
) -> tuple[Any, dict[str, str]]:
    """Re-bind the citations every note in one collection carries."""
    if not isinstance(notes, list):
        return notes, {}
    rewritten: list[Any] = []
    edge_map: dict[str, str] = {}
    for note in notes:
        if not isinstance(note, dict) or not isinstance(note.get('citations'), list):
            rewritten.append(note)
            continue
        entries, found = rekey_citation_entries(
            note['citations'], mapping=mapping, bindings=bindings,
            edge_for=_note_edge_for(note.get('event_id'), note.get('revision')),
        )
        edge_map.update(found)
        rewritten.append({**note, 'citations': entries} if found else note)
    return rewritten, edge_map


def rekey_record_citations(
    payload: dict[str, Any],
    *,
    mapping: dict[str, str],
    bindings: dict[str, dict[str, str]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Re-bind one record's body and note citations; see :func:`rekey_citation_entries`."""
    if not mapping:
        return payload, {}
    from daecore.memory.citations import edge_identity

    edge_map: dict[str, str] = {}
    rewritten = payload
    entries = payload.get('citations')
    if isinstance(entries, list) and entries:
        record_id = str(payload['id'])
        incarnation_id = str(payload['incarnation_id'])
        rebound, found = rekey_citation_entries(
            entries, mapping=mapping, bindings=bindings,
            edge_for=lambda target, source_quote, target_quote: edge_identity(
                source_id=record_id, source_incarnation_id=incarnation_id, target=target,
                source_quote=source_quote, target_quote=target_quote,
            ),
        )
        if found:
            edge_map.update(found)
            rewritten = {**rewritten, 'citations': rebound}
    metadata = payload.get('metadata')
    if isinstance(metadata, dict):
        new_metadata = dict(metadata)
        notes_changed = False
        for key in ('annotations', 'annotations_stale'):
            notes, found = _rekey_note_entries(metadata.get(key), mapping=mapping, bindings=bindings)
            if found:
                edge_map.update(found)
                new_metadata[key] = notes
                notes_changed = True
        if notes_changed:
            rewritten = {**rewritten, 'metadata': new_metadata}
    return rewritten, edge_map


def rekey_event_citations(
    payload: dict[str, Any],
    *,
    mapping: dict[str, str],
    bindings: dict[str, dict[str, str]],
    citing_incarnations: dict[str, str],
    edge_map: dict[str, str],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Re-bind the citations one event carries and its bare edge references.

    A citation-change event follows its record, so its history replays to
    the record's re-bound set even when the record cites nothing now.
    Reason citations belong to their correction and always follow the target.
    """
    metadata = payload.get('metadata')
    if not mapping or not isinstance(metadata, dict):
        return payload, {}
    event_type = payload.get('event_type')
    if event_type == 'citations_changed':
        record_id = str(payload.get('record_id'))
        incarnation_id = citing_incarnations.get(record_id)
        if incarnation_id is None:
            return payload, {}
        from daecore.memory.citations import edge_identity

        added, found = rekey_citation_entries(
            metadata.get('added'), mapping=mapping, bindings=bindings,
            edge_for=lambda target, source_quote, target_quote: edge_identity(
                source_id=record_id, source_incarnation_id=incarnation_id, target=target,
                source_quote=source_quote, target_quote=target_quote,
            ),
        )
        combined = {**edge_map, **found}
        metadata = {
            **metadata,
            'added': added,
            'removed': [combined.get(str(edge), edge) for edge in metadata.get('removed') or []],
            'reasserted': [combined.get(str(edge), edge) for edge in metadata.get('reasserted') or []],
        }
        return {**payload, 'metadata': metadata}, found
    if event_type in {'annotated', 'annotation_edited'} and isinstance(metadata.get('citations'), list):
        pointer = payload.get('event_id') if event_type == 'annotated' else metadata.get('annotation_event_id')
        entries, found = rekey_citation_entries(
            metadata['citations'], mapping=mapping, bindings=bindings,
            edge_for=_note_edge_for(pointer, metadata.get('revision')),
        )
        if not found:
            return payload, {}
        return {**payload, 'metadata': {**metadata, 'citations': entries}}, found
    if event_type == 'superseded' and isinstance(metadata.get('reason_citations'), list):
        from daecore.memory.citations import reason_edge_identity

        correction_id = str(metadata.get('correction_id'))
        entries, found = rekey_citation_entries(
            metadata['reason_citations'], mapping=mapping, bindings=bindings,
            edge_for=lambda target, source_quote, target_quote: reason_edge_identity(
                correction_id=correction_id, target=target,
                source_quote=source_quote, target_quote=target_quote,
            ),
        )
        if not found:
            return payload, {}
        return {**payload, 'metadata': {**metadata, 'reason_citations': entries}}, found
    return payload, {}
