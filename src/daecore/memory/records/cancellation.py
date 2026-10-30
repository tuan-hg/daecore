"""Body-free inverse evidence that survives the removal of a correction winner.

Public memory identities may recur. Every participant and snapshot pointer is
therefore bound to an exact saved instance. Snapshot pointers use commitments;
their raw identities live only in the separately minimizable reference table.
An erased participant keeps its commitments, never its restoration snapshot.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from copy import deepcopy
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field

from daecore.evidence_identity import EvidenceKind, derive, require_canonical_kind
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_occurrences import (
    CorrectionHistoryError,
    WinnerDisposition,
    validate_snapshot,
    verify_canceled_effects,
    verify_winner_effects,
)
from daecore.memory.records.exclusion_identity import instance_commitment
from daecore.memory.records.succession import (
    SUCCESSION_KEY,
    SuccessionEndpoint,
    merge_succession_proofs,
)
from daecore.time_utils import format_time, parse_time

CANCELLATION_SCHEMA_VERSION = 1
_HEX = re.compile(r'[0-9a-f]{64}')


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def _hex(value):
    if not isinstance(value, str) or _HEX.fullmatch(value) is None:
        raise ValueError('a cancellation commitment must be 64 lowercase hex characters')
    return value


def _time(value):
    if not isinstance(value, str) or format_time(parse_time(value)) != value:
        raise ValueError('a cancellation time must be canonical UTC')


def _require_fields(value, fields, message, *, list_fields=()):
    """All cancellation wire objects are closed records; collections stay lists."""
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(message)
    if any(not isinstance(value[key], list) for key in list_fields):
        raise ValueError(message)


@dataclass(frozen=True)
class CancellationReference:
    commitment: str
    record_id: str | None
    incarnation_id: str | None

    def __post_init__(self):
        _hex(self.commitment)
        if self.record_id is None:
            if self.incarnation_id is not None:
                raise ValueError('an erased cancellation reference cannot retain its incarnation')
        elif instance_commitment(self.record_id, self.incarnation_id) != self.commitment:
            raise ValueError('a cancellation reference does not match its saved instance')

    @classmethod
    def from_pair(cls, record_id, incarnation_id):
        return cls(instance_commitment(record_id, incarnation_id), record_id, incarnation_id)

    @classmethod
    def from_dict(cls, value):
        _require_fields(value, {'commitment', 'record_id', 'incarnation_id'},
                        'invalid cancellation reference fields')
        return cls(**value)

    def to_dict(self):
        return {'commitment': self.commitment, 'record_id': self.record_id, 'incarnation_id': self.incarnation_id}

    def minimize(self, exclusions):
        if self.record_id is not None and exclusions.matching(self.record_id, self.incarnation_id):
            return replace(self, record_id=None, incarnation_id=None)
        return self

    def resolve_successor(self, state, exclusions, allow_opaque):
        if self.record_id is not None:
            endpoint = SuccessionEndpoint(state, self.record_id, self.incarnation_id)
        elif exclusions is not None and self.commitment in exclusions.instances:
            endpoint = merge_succession_proofs([exclusions.resolved_routes[key]
                                                for key in exclusions.instances[self.commitment]])
        elif allow_opaque:
            endpoint = SuccessionEndpoint('unavailable')
        else:
            raise ValueError('a cancellation prior successor lacks exclusion evidence')
        return endpoint


    def union(self, other):
        if self.commitment != other.commitment:
            raise ValueError('different cancellation references cannot merge')
        if self.record_id is None or other.record_id is None:
            return replace(self, record_id=None, incarnation_id=None)
        if self != other:
            raise ValueError('conflicting cancellation instance evidence')
        return self


@dataclass(frozen=True)
class CancellationParticipant:
    commitment: str
    role: str
    event_id: str | None
    state_commitment: str
    before: dict | None

    def __post_init__(self):
        _hex(self.commitment)
        _hex(self.state_commitment)
        if self.role not in {'target', 'winner'}:
            raise ValueError('invalid cancellation participant role')
        if self.role == 'target':
            require_canonical_kind(self.event_id, EvidenceKind.EVENT, operation='cancellation target event')
        elif self.event_id is not None:
            raise ValueError('a cancellation winner cannot own a target event')
        if self.before is not None and _digest(self.before) != self.state_commitment:
            raise ValueError('a cancellation snapshot does not match its commitment')

    @classmethod
    def from_dict(cls, value):
        _require_fields(value, {'commitment', 'role', 'event_id', 'state_commitment', 'before'},
                        'invalid cancellation participant fields')
        return cls(**deepcopy(value))

    def to_dict(self):
        return {'commitment': self.commitment, 'role': self.role, 'event_id': self.event_id,
                'state_commitment': self.state_commitment, 'before': deepcopy(self.before)}

    def identity(self):
        return self.commitment, self.role, self.event_id, self.state_commitment

    def require_restoration(self, reference, disposition):
        """Created winners have no preimage; erased participants cannot keep one."""
        if self.role == 'winner' and disposition is WinnerDisposition.CREATED:
            valid = (self.before, self.state_commitment) == (None, _digest(None))
            reason = 'a newly created winner cannot have a prior snapshot'
        elif reference.record_id is None:
            valid = self.before is None
            reason = 'an erased participant cannot retain its snapshot'
        else:
            valid = self.before is not None
            reason = 'a retained participant requires its restoration snapshot'
        if not valid:
            raise ValueError(reason)


def _snapshot_template(snapshot, *, participant, targets, reference):
    """Retain only fields the inverse owns, with exact-instance pointer bindings."""
    if snapshot is None:
        return None
    winner = 'linked_memory_ids' in snapshot
    validate_snapshot(snapshot, winner=winner)
    result = deepcopy(snapshot)
    result.pop('incarnation_id')
    result.pop('superseded_by')
    route = result.pop(SUCCESSION_KEY)
    if route is not None:
        endpoint = SuccessionEndpoint.from_dict(route)
        result[SUCCESSION_KEY] = {'state': endpoint.state}
        if endpoint.target_id is not None:
            result[SUCCESSION_KEY]['target'] = reference(endpoint.target_id, endpoint.target_incarnation_id)
    else:
        result[SUCCESSION_KEY] = None
    if winner:
        # The inverse removes only the links this operation added to its targets.
        # Unrelated links remain on the retained winner and need no extra archive.
        result['linked_memory_ids'] = sorted(targets[identity] for identity in snapshot['linked_memory_ids']
                                             if identity in targets)
    if snapshot['incarnation_id'] != participant.incarnation_id:
        raise ValueError('the cancellation snapshot belongs to another saved instance')
    return result


def dependency_commitments(entries):
    """Compare prior incoming links without preserving their paths or identities."""
    return tuple(sorted({_digest(tuple(entry)) for entry in entries}))


@dataclass(frozen=True)
class CancellationAudit:
    """One actual undo, distinct from the inverse on which devices can agree."""

    identity: str
    at: str
    actor: tuple[str | None, str | None, str | None]
    dependencies: tuple[str, ...] = ()
    retry_digest: str | None = None

    def __post_init__(self):
        _hex(self.identity)
        _time(self.at)
        if (not isinstance(self.actor, tuple) or len(self.actor) != 3
                or any(not isinstance(value, str | None) for value in self.actor)):
            raise ValueError('invalid cancellation authorship')
        if self.dependencies != tuple(sorted(set(self.dependencies))):
            raise ValueError('cancellation dependencies must be unique and ordered')
        for identity in self.dependencies:
            require_canonical_kind(identity, EvidenceKind.CORRECTION, operation='cancellation dependency')
        if self.retry_digest is not None:
            _hex(self.retry_digest)

    def to_dict(self):
        return {'identity': self.identity, 'at': self.at, 'actor': list(self.actor),
                'dependencies': list(self.dependencies), 'retry_digest': self.retry_digest}

    @classmethod
    def from_dict(cls, value):
        _require_fields(value, {'identity', 'at', 'actor', 'dependencies', 'retry_digest'},
                        'invalid cancellation audit fields', list_fields=('actor', 'dependencies'))
        return cls(value['identity'], value['at'], tuple(value['actor']), tuple(value['dependencies']), value['retry_digest'])


class _AuditFacts:
    """One ordered set of independent undo facts, never a device-clock winner."""

    def __init__(self, audits, original_at):
        message = 'a cancellation requires distinct ordered undo audit facts'
        if not isinstance(audits, tuple) or not audits:
            raise ValueError(message)
        if not all(isinstance(audit, CancellationAudit) for audit in audits):
            raise ValueError(message)
        identities = tuple(audit.identity for audit in audits)
        if identities != tuple(sorted(set(identities))):
            raise ValueError(message)
        if any(parse_time(audit.at) < parse_time(original_at) for audit in audits):
            raise ValueError('a cancellation cannot precede its correction')
        self.by_identity = dict(zip(identities, audits, strict=True))
        self.dependencies = tuple(sorted({identity for audit in audits for identity in audit.dependencies}))
        self.times = frozenset(audit.at for audit in audits)

    def merge(self, other):
        facts = self.by_identity.copy()
        for identity, audit in other.by_identity.items():
            previous = facts.setdefault(identity, audit)
            if previous != audit:
                raise ValueError('conflicting facts for one cancellation audit identity')
        return tuple(facts[key] for key in sorted(facts))


class _ParticipantBinding:
    """Validated participant roles and references shared by all inverse readers."""

    def __init__(self, decision):
        self.references = self._references(decision.references)
        self._require_participants(decision.participants, self.references)
        self.targets = tuple(item for item in decision.participants if item.role == 'target')
        winners = tuple(item for item in decision.participants if item.role == 'winner')
        self._require_targets(decision.mode, decision.header_id)
        self._require_winner(winners, decision.winner_disposition, decision.mode)
        self.winner = next(iter(winners), None)
        self.winner_reference = self.references[self.winner.commitment] if self.winner is not None else None

    @staticmethod
    def _references(references):
        refs = {item.commitment: item for item in references}
        if (len(refs) != len(references)
                or tuple(refs) != tuple(sorted(refs))):
            raise ValueError('cancellation references must have unique ordered commitments')
        return refs

    @staticmethod
    def _require_participants(participants, refs):
        subjects = {item.commitment for item in participants}
        if len(subjects) != len(participants) or not subjects <= refs.keys():
            raise ValueError('cancellation participants require distinct exact references')

    def _require_targets(self, mode, header_id):
        targets = self.targets
        valid_count = len(targets) >= 2 if mode == 'merge' else len(targets) == 1
        if not valid_count:
            raise ValueError('cancellation target count disagrees with its mode')
        if len({item.event_id for item in targets}) != len(targets) or targets[0].event_id != header_id:
            raise ValueError('cancellation target events disagree with their header')

    @staticmethod
    def _require_winner(winners, disposition, mode):
        no_winner = disposition is WinnerDisposition.NONE
        if len(winners) != (0 if no_winner else 1) or no_winner != (mode == 'retire'):
            raise ValueError('cancellation winner disagrees with its disposition')

    def winner_instance(self, winner):
        ref = self.winner_reference
        if winner is not None:
            if ref is None or ref.commitment != instance_commitment(winner.id, winner.incarnation_id):
                raise CorrectionHistoryError('the cancellation does not own this winner instance')
            return winner.id, winner.incarnation_id
        return (ref.record_id, ref.incarnation_id) if ref is not None else (None, None)


@dataclass(frozen=True)
class Cancellation:
    correction_id: str
    mode: str
    original_at: str
    header_id: str
    winner_disposition: WinnerDisposition
    participants: tuple[CancellationParticipant, ...]
    references: tuple[CancellationReference, ...]
    owned_event_ids: tuple[str, ...]
    incoming_before: tuple[str, ...]
    audits: tuple[CancellationAudit, ...]
    _binding: _ParticipantBinding = dataclass_field(init=False, repr=False, compare=False)
    _audit_facts: _AuditFacts = dataclass_field(init=False, repr=False, compare=False)

    def __post_init__(self):
        require_canonical_kind(self.correction_id, EvidenceKind.CORRECTION, operation='canceled correction')
        require_canonical_kind(self.header_id, EvidenceKind.EVENT, operation='canceled operation header')
        _time(self.original_at)
        object.__setattr__(self, '_audit_facts', _AuditFacts(self.audits, self.original_at))
        self._validate_mode()
        object.__setattr__(self, '_binding', _ParticipantBinding(self))
        self._validate_restoration_snapshots(self._binding.references)
        self._validate_evidence()
        self._validate_incoming()

    def _validate_mode(self):
        if not isinstance(self.winner_disposition, WinnerDisposition):
            raise ValueError('invalid cancellation winner disposition')
        if self.mode not in {'replace', 'merge', 'retire'}:
            raise ValueError('invalid cancellation mode')

    def _validate_restoration_snapshots(self, refs):
        for item in self.participants:
            item.require_restoration(refs[item.commitment], self.winner_disposition)
            if item.before is not None:
                self.snapshot(item, allow_opaque=True)

    def _validate_evidence(self):
        for field in (self.owned_event_ids, self.dependencies):
            if len(set(field)) != len(field):
                raise ValueError('cancellation evidence contains duplicate operation identities')
        for identity in self.owned_event_ids:
            require_canonical_kind(identity, EvidenceKind.EVENT, operation='cancellation-owned effect')
        for identity in self.dependencies:
            require_canonical_kind(identity, EvidenceKind.CORRECTION, operation='cancellation dependency')
        if self.correction_id in self.dependencies:
            raise ValueError('a cancellation cannot depend on itself')

    def _validate_incoming(self):
        if self.incoming_before != tuple(sorted(set(self.incoming_before))):
            raise ValueError('cancellation dependency commitments must be unique and ordered')
        for value in self.incoming_before:
            _hex(value)
        if self.winner_disposition is not WinnerDisposition.REOPENED_RETIRED and self.incoming_before:
            raise ValueError('only a reopened winner compares a prior reference period')

    @property
    def dependencies(self):
        return self._audit_facts.dependencies

    @property
    def canceled_at(self):
        # A previously absent canonical audit row needs a stable representative.
        # Identity order is not a clock winner; all undo facts remain attached.
        return self.audits[0].at

    @property
    def actor(self):
        return self.audits[0].actor

    def with_dependencies(self, dependencies):
        if len(self.audits) != 1:
            raise ValueError('only a new local undo can seal its dependency proof')
        return replace(self, audits=(replace(self.audits[0], dependencies=tuple(sorted(dependencies))),))

    @property
    def reference_map(self):
        return dict(self._binding.references)

    @property
    def winner(self):
        return self._binding.winner

    @property
    def targets(self):
        return self._binding.targets

    def winner_effects(self, history, *, winner=None):
        """The same exact ownership proof survives erasure of the original header."""
        winner_id, incarnation = self._binding.winner_instance(winner)
        if winner_id is None:
            if history:
                raise CorrectionHistoryError('an erased winner cannot own another instance history')
            return []
        return verify_winner_effects(
            history, correction_id=self.correction_id, winner_id=winner_id,
            winner_incarnation_id=incarnation, disposition=self.winner_disposition,
            header_id=self.header_id, owned_event_ids=self.owned_event_ids,
        )

    def canceled_effects(self, operation_events, winner_history):
        """Prove retained canceled bookkeeping without reviving erased participants."""
        inverse = self._bound_inverse_events(operation_events)
        if inverse is None:
            return None  # Admitted authority is not proof that this snapshot applied it.
        inverse_ids = {self.inverse_event_id(part) for part in self.participants}
        effects = self.winner_effects(winner_history)
        ref = self._binding.winner_reference
        # The original target's audit row may have been erased. The sealed
        # inverse still owns this exact citation cleanup event on its survivor.
        citation_inverse = self.inverse_event_id(self.winner, effect='citations') if self.winner is not None else None
        compensating = verify_canceled_effects(
            effects, inverse, winner_history, correction_id=self.correction_id,
            winner_id=ref.record_id if ref else None, header_id=self.header_id,
            compensating_ids={event.event_id for event in winner_history if event.event_id == citation_inverse},
        )
        return {part.event_id for part in self.targets} | {event.event_id for event in effects} | inverse_ids | compensating

    def _bound_inverse_events(self, operation_events):
        inverse_ids = {self.inverse_event_id(part) for part in self.participants}
        inverse = [event for event in operation_events if event.event_id in inverse_ids]
        if not inverse:
            return None
        binding = {'correction_id': self.correction_id, 'operation_head': self.header_id,
                   'cancellation_commitment': self.commitment}
        for event in inverse:
            bound = event.event_type is MemoryEventType.CORRECTION_REVERTED
            if bound:
                bound = all(event.metadata.get(key) == expected for key, expected in binding.items())
            if not bound:
                raise CorrectionHistoryError('the cancellation lacks its bound canonical inverse')
        return inverse

    def snapshot(self, participant, *, exclusions=None, allow_opaque=False):
        if participant.before is None:
            return None
        refs = self.reference_map
        subject = refs[participant.commitment]
        result = deepcopy(participant.before)
        result['incarnation_id'] = subject.incarnation_id
        route = result[SUCCESSION_KEY]
        if route is not None:
            endpoint = _restored_succession(route, refs, exclusions, allow_opaque)
            result[SUCCESSION_KEY] = endpoint.to_dict()
            result['superseded_by'] = endpoint.target_id
        else:
            result['superseded_by'] = None
        if 'linked_memory_ids' in result:
            self._restore_target_links(result, refs)
        validate_snapshot(result, winner=participant.role == 'winner')
        return result

    def _restore_target_links(self, result, refs):
        links = result['linked_memory_ids']
        if (not isinstance(links, list) or links != sorted(set(links))
                or not set(links) <= {item.commitment for item in self.targets}):
            raise ValueError('the cancellation link basis must reference its own targets')
        result['linked_memory_ids'] = [refs[key].record_id for key in links if refs[key].record_id is not None]

    @classmethod
    def capture(cls, occurrence, *, canceled_at, incoming_before=(), dependencies=(), retry_digest=None,
                actor=(None, None, None)):
        if not occurrence.complete or occurrence.legacy or occurrence.canceled:
            raise ValueError('cancellation requires a complete effective correction occurrence')
        refs = {}

        def reference(identity, incarnation):
            ref = CancellationReference.from_pair(identity, incarnation)
            refs[ref.commitment] = ref
            return ref.commitment

        targets = {event.record_id: reference(event.record_id, event.metadata['snapshot']['incarnation_id'])
                   for event in occurrence.targets}
        participants = []
        for event in occurrence.targets:
            ref = refs[targets[event.record_id]]
            before = _snapshot_template(event.metadata['snapshot'], participant=ref, targets=targets, reference=reference)
            participants.append(CancellationParticipant(ref.commitment, 'target', event.event_id, _digest(before), before))
        if occurrence.winner_id is not None:
            key = reference(occurrence.winner_id, occurrence.winner_incarnation_id)
            before = _snapshot_template(occurrence.winner_before, participant=refs[key], targets=targets, reference=reference)
            participants.append(CancellationParticipant(key, 'winner', None, _digest(before), before))
        return cls(occurrence.correction_id, occurrence.mode, format_time(occurrence.header.created_at),
                   occurrence.header.event_id, occurrence.winner_disposition,
                   tuple(participants), tuple(refs[key] for key in sorted(refs)), occurrence.owned_event_ids,
                   dependency_commitments(incoming_before),
                   (CancellationAudit(secrets.token_hex(32), format_time(canceled_at), actor,
                                      tuple(sorted(dependencies)), retry_digest),))

    def identity(self):
        """Immutable operation binding, unchanged by authorized privacy minimization."""
        return (self.correction_id, self.mode, self.original_at, self.header_id,
                self.winner_disposition.value, tuple(item.identity() for item in self.participants),
                tuple(item.commitment for item in self.references), self.owned_event_ids,
                self.incoming_before)

    @property
    def commitment(self):
        return _digest(self.identity())

    def inverse_event_id(self, participant, *, effect='state'):
        return derive(EvidenceKind.EVENT, f'correction-inverse-v1:{self.correction_id}:{participant.commitment}:{effect}')

    def minimize_event(self, event):
        """Replace only this decision's target event with a body-free audit fact."""
        self._require_target_event(event)
        metadata = event.metadata
        if event.event_type is MemoryEventType.CANCELED_CORRECTION:
            if (metadata['cancellation_commitment'] != self.commitment
                    or metadata['canceled_at'] not in self._audit_facts.times):
                raise CorrectionHistoryError('the canceled fact disagrees with its authenticated decision')
            return event
        if event.event_type is not MemoryEventType.SUPERSEDED:
            raise CorrectionHistoryError('only a supersession target can become a canceled fact')
        metadata = {key: deepcopy(value) for key, value in metadata.items() if key != 'reason_citations'}
        metadata.update(cancellation_commitment=self.commitment, canceled_at=self.canceled_at)
        return replace(event, event_type=MemoryEventType.CANCELED_CORRECTION, reason=None, metadata=metadata)

    def _require_target_event(self, event):
        part = next((part for part in self.targets if part.event_id == event.event_id), None)
        metadata = event.metadata
        message = 'a cancellation cannot minimize another decision or saved instance'
        if part is None:
            raise CorrectionHistoryError(message)
        if (metadata.get('correction_id'), metadata.get('operation_head')) != (self.correction_id, self.header_id):
            raise CorrectionHistoryError(message)
        if format_time(event.created_at) != self.original_at:
            raise CorrectionHistoryError(message)
        if instance_commitment(event.record_id, metadata['snapshot']['incarnation_id']) != part.commitment:
            raise CorrectionHistoryError(message)

    def minimize(self, exclusions):
        refs = tuple(item.minimize(exclusions) for item in self.references)
        return replace(self, references=refs, participants=self._retained_participants(refs))

    def _retained_participants(self, refs):
        erased = {item.commitment for item in refs if item.record_id is None}
        return tuple(replace(item, before=None) if item.commitment in erased else item for item in self.participants)

    def validate_exclusions(self, exclusions):
        for ref in self.references:
            if ref.record_id is None and ref.commitment not in exclusions.instances:
                raise ValueError('an erased cancellation reference requires exact-instance exclusion evidence')
        if self.winner_disposition is WinnerDisposition.CREATED and self.winner.commitment not in exclusions.instances:
            raise ValueError('a canceled created winner requires exact-instance exclusion evidence')

    def union(self, other):
        if self.identity() != other.identity():
            raise ValueError('conflicting immutable cancellation decisions')
        refs = tuple(left.union(right) for left, right in zip(self.references, other.references, strict=True))
        audits = self._audit_facts.merge(other._audit_facts)
        return replace(self, references=refs, audits=audits, participants=self._retained_participants(refs))

    def to_dict(self):
        return {'schema_version': CANCELLATION_SCHEMA_VERSION, 'correction_id': self.correction_id, 'mode': self.mode,
                'original_at': self.original_at, 'header_id': self.header_id,
                'winner_disposition': self.winner_disposition.value,
                'participants': [item.to_dict() for item in self.participants],
                'references': [item.to_dict() for item in self.references], 'owned_event_ids': list(self.owned_event_ids),
                'incoming_before': list(self.incoming_before), 'audits': [audit.to_dict() for audit in self.audits]}

    @classmethod
    def from_dict(cls, value):
        fields = {'schema_version', 'correction_id', 'mode', 'original_at', 'header_id',
                  'winner_disposition', 'participants', 'references', 'owned_event_ids', 'incoming_before',
                  'audits'}
        _require_fields(value, fields, 'invalid or unsupported cancellation descriptor',
                        list_fields=('participants', 'references', 'owned_event_ids', 'incoming_before', 'audits'))
        if type(value['schema_version']) is not int or value['schema_version'] != CANCELLATION_SCHEMA_VERSION:
            raise ValueError('invalid or unsupported cancellation descriptor')
        return cls(**{key: value[key] for key in fields - {'schema_version', 'winner_disposition', 'participants',
                                                         'references', 'owned_event_ids', 'incoming_before', 'audits'}},
                   winner_disposition=WinnerDisposition(value['winner_disposition']),
                   participants=tuple(CancellationParticipant.from_dict(item) for item in value['participants']),
                   references=tuple(CancellationReference.from_dict(item) for item in value['references']),
                   owned_event_ids=tuple(value['owned_event_ids']), incoming_before=tuple(value['incoming_before']),
                   audits=tuple(CancellationAudit.from_dict(item) for item in value['audits']))


def _restored_succession(route, refs, exclusions, allow_opaque):
    """Resolve exact saved instances; an erased pointer needs exclusion proof."""
    if not isinstance(route, dict) or set(route) not in ({'state'}, {'state', 'target'}):
        raise ValueError('invalid cancellation prior succession')
    if 'target' in route:
        ref = refs[route['target']]
        endpoint = ref.resolve_successor(route['state'], exclusions, allow_opaque)
        if route['state'] not in {'successor', 'unavailable'}:
            raise ValueError('only a prior successor can carry a target')
    else:
        endpoint = SuccessionEndpoint.from_dict(route)
    return endpoint



def ordered_cancellations(cancellations):
    """Dependencies are canceled first; cycles or missing authenticated bases refuse."""
    indexed = {item.correction_id: item for item in cancellations}
    if len(indexed) != len(cancellations):
        raise ValueError('duplicate cancellation decisions')
    ordered, visited, visiting = [], set(), set()
    for root in sorted(indexed):
        pending = [(root, False)]
        while pending:
            identity, expanded = pending.pop()
            if expanded:
                visiting.remove(identity)
                visited.add(identity)
                ordered.append(indexed[identity])
                continue
            if identity in visited:
                continue
            if identity in visiting or identity not in indexed:
                raise ValueError('cancellation dependencies are cyclic or incomplete')
            visiting.add(identity)
            pending.append((identity, True))
            pending.extend((key, False) for key in reversed(indexed[identity].dependencies))
    return tuple(ordered)
