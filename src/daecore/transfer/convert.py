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
canonical, how provenance and the established bounded note/wording FIFOs
combine, which events remain true afterwards, and how the relationship graph
is re-keyed.
Every rule here is a pure function of the source snapshot and receive-request
identity. Retrying one request therefore reproduces its manifest while a later
transfer remains a distinct lifecycle occurrence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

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
# Which native events may cross, and what they mean afterwards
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
        MemoryEventType.SOURCE_WITHDRAWN.value,
        MemoryEventType.HOLD_CREATED.value,
        MemoryEventType.HOLD_RELEASED.value,
        MemoryEventType.HOLD_REVALIDATION_FAILED.value,
        MemoryEventType.RESTAMPED.value,
    })


def classify_native_event(event_type: str, record_id: str) -> str:
    """Return ``'drop'``, ``'keep'``, or raise for an event that cannot convert."""
    from daecore.memory.schema import MemoryEventType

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
    about the body, and its authoritative event must keep matching the note
    denormalized on the record.
    """
    from daecore.memory.schema import MemoryEventType

    if event.event_type is MemoryEventType.ANNOTATED:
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
    observed_at: datetime | None = None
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
        observed = record.observed_at or created
        self.observed_at = observed if self.observed_at is None else min(self.observed_at, observed)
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
    """Fold contributor notes through the ordinary bounded live/stale FIFOs.

    A note explains a specific body. When a contributor's wording differs from
    the canonical body, its live notes move to the stale archive -- the same
    rule native re-sync already applies when a source rewrites its text -- so
    the note stays auditable without silently qualifying words nobody
    annotated.
    """
    from daecore.memory.schema import (
        ANNOTATIONS_CAP,
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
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
        key=lambda payload: (
            str(payload.get('created_at') or ''),
            str(payload.get('id') or ''),
        ),
    )
    for payload in ordered_contributors:
        metadata = payload.get('metadata') or {}
        same_body = str(payload.get('content') or '') == canonical_body
        for item in metadata.get(ANNOTATIONS_KEY) or []:
            (incoming_live if same_body else incoming_stale).append(dict(item))
        for item in metadata.get(ANNOTATIONS_STALE_KEY) or []:
            incoming_stale.append(dict(item))
    for notes in (incoming_live, incoming_stale):
        notes.sort(key=lambda item: (str(item.get('at') or ''), str(item.get('event_id') or '')))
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
        # note already attached to that owned record. Fill only unused slots,
        # choosing the newest incoming notes when more arrive than fit.
        live_room = max(0, ANNOTATIONS_CAP - len(canonical_live))
        stale_room = max(0, ANNOTATIONS_CAP - len(canonical_stale))
        live = canonical_live + (incoming_live[-live_room:] if live_room else [])
        stale = canonical_stale + (incoming_stale[-stale_room:] if stale_room else [])
        return live, stale
    # A native-only collapse has no pre-existing owned record to protect, so
    # it follows the ordinary oldest-first FIFO bound across all contributors.
    live = sorted(
        [*canonical_live, *incoming_live],
        key=lambda item: (str(item.get('at') or ''), str(item.get('event_id') or '')),
    )
    stale = sorted(
        [*canonical_stale, *incoming_stale],
        key=lambda item: (str(item.get('at') or ''), str(item.get('event_id') or '')),
    )
    return live[-ANNOTATIONS_CAP:], stale[-ANNOTATIONS_CAP:]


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
        key=lambda item: (
            str(item.get('created_at') or ''),
            str(item.get('id') or ''),
        ),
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

    Nothing about the move is a boost: the record is created at the instant the
    old device first saw it, under the ordinary automatic tier, so a memory
    that was already old stays dormant instead of looking freshly written. Its
    lifecycle derives from the one owned creation event this conversion mints;
    every other event a mirror may carry is non-qualifying by policy, so it
    cannot move the anchor.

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
        observed_at=target.observed_at or target.first_seen,
        valid_at=target.first_seen,
        invalid_at=None if target.any_current else target.invalid_at,
        linked_memory_ids=_combined_links(contributors),
        tags=[],
        evidence={},
        superseded_by=None,
        metadata=metadata,
        zone=str(winner.get('zone') or 'unanchored'),
        code_anchors=[],
        facet_posteriors=winner.get('facet_posteriors'),
        classifier_version=winner.get('classifier_version'),
        tau_version=winner.get('tau_version'),
        declared_types=None,
        workspace_id=None,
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
        metadata={CONTINUITY_NATIVE_RECORDS_KEY: int(target.count)},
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


# ---------------------------------------------------------------------------
# Relationships
# ---------------------------------------------------------------------------


def combine_edges(group: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Fold relationships whose endpoints collapsed onto one identity.

    Endpoint collapse can turn several distinct relationships into one. The
    combination is a pure function of the group, ordered by each relationship's
    own source identity, so staging order never chooses the winner.
    """
    from daecore.memory.schema import MemoryEdge
    from daecore.time_utils import format_time, parse_time

    subject = str(group[0][0]) if group else '<missing>'
    try:
        ordered = [
            payload
            for _source_key, payload in sorted(group, key=lambda item: item[0])
        ]
        base = dict(ordered[0])
        weight = max(float(item.get('weight') or 0.0) for item in ordered)
        activations = sum(
            max(0, int(item.get('activation_count') or 0)) for item in ordered
        )
        created_values = [parse_time(item['created_at']) for item in ordered]
        updated_values = [parse_time(item['updated_at']) for item in ordered]
        if any(value is None for value in (*created_values, *updated_values)):
            raise ValueError('relationship timestamps must be canonical')
        created = min(created_values)
        updated = max(updated_values)
        last_activated = [
            parsed
            for item in ordered
            if item.get('last_activated_at')
            for parsed in [parse_time(item['last_activated_at'])]
        ]
        if any(value is None for value in last_activated):
            raise ValueError('relationship activation timestamp must be canonical')
        metadata: dict[str, Any] = {}
        for item in ordered:
            for key, value in sorted((item.get('metadata') or {}).items()):
                metadata.setdefault(key, value)
        base.update({
            'weight': weight,
            'activation_count': activations,
            'created_at': format_time(created),
            'updated_at': format_time(updated),
            'last_activated_at': (
                format_time(max(last_activated)) if last_activated else None
            ),
            'metadata': metadata,
        })
        return MemoryEdge.from_dict(base).to_dict()
    except (KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'relationship {subject} cannot be combined under the current contract: '
            f'{type(exc).__name__}',
            repair='daecore doctor --verbose',
        ) from exc


__all__ = [
    'ABSORBED_NATIVE_DOMAIN',
    'CONVERTED_CREATION_DOMAIN',
    'CONTINUITY_NATIVE_RECORDS_KEY',
    'MAX_COMBINED_MEMBER_BYTES',
    'MERGE_REFUSAL_CODE',
    'NativeTarget',
    'absorbed_native_event',
    'absorbed_native_event_id',
    'build_converted_record',
    'classify_native_event',
    'combine_edges',
    'converted_creation_event',
    'converted_creation_event_id',
    'merge_native_into_owned',
    'native_event_metadata',
    'native_target_id',
    'normalize_links',
    'sort_key',
    'transferable_native_event_types',
]
