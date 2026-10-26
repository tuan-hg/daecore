"""One correction occurrence, its participants and the state its inverse owns.

Memory identity can recur in several decisions. This reader groups events by
operation identity and keeps effective retirement separate from retained history.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.authoring import MODEL_ATTRIBUTION_KEY, validate_event_attribution
from daecore.memory.records.authorship import author_chain
from daecore.memory.records.contracts import (
    READOPTION_MAX_HOPS,
    SAC_FIRST_RECORDED_KEY,
    MemoryEventType,
)
from daecore.memory.records.correction_effects import CorrectionHistoryError
from daecore.memory.records.succession import (
    ERASURE_SUCCESSION_KEY,
    SUCCESSION_KEY,
    SuccessionEndpoint,
    scrub_historical_succession,
)
from daecore.time_utils import format_time, parse_time

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord

CORRECTION_OCCURRENCE_SCHEMA_VERSION = 2
CORRECTION_HISTORY_TYPES = frozenset({MemoryEventType.SUPERSEDED, MemoryEventType.CANCELED_CORRECTION})
REOPENED_INCARNATION_KEY = 'reopened_incarnation_id'
_PROVENANCE_FIELDS = ('producer_history', 'corroboration_origins')
_OCCURRENCE_BINDING_FIELDS = frozenset({
    'correction_id', 'target_id', 'winner_id', 'winner_incarnation_id', 'winner_disposition',
    'mode', 'snapshot', 'operation_head', 'operation_head_target',
})


class WinnerDisposition(str, Enum):
    NONE = 'none'
    CREATED = 'created'
    REUSED_CURRENT = 'reused_current'
    REOPENED_RETIRED = 'reopened_retired'


def _instance(value: object) -> None:
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise CorrectionHistoryError('a correction participant needs its exact saved instance')


def reopening_instance(event: MemoryEvent) -> str | None:
    """A retained winner owns its opening even if the correction targets leave."""
    if REOPENED_INCARNATION_KEY not in event.metadata:
        return None
    metadata = event.metadata
    if event.event_type is not MemoryEventType.REAFFIRMED:
        raise CorrectionHistoryError('only a correction assertion can reopen retained memory')
    require_canonical_kind(event.record_id, EvidenceKind.MEMORY, operation='reopened memory')
    _instance(metadata[REOPENED_INCARNATION_KEY])
    require_canonical_kind(metadata.get('correction_id'), EvidenceKind.CORRECTION, operation='reopening decision')
    require_canonical_kind(metadata.get('operation_head'), EvidenceKind.EVENT, operation='reopening header')
    if metadata.get('operation_head_erased') is True:
        if metadata.get('operation_head_target') is not None:
            raise CorrectionHistoryError('an erased reopening header cannot retain its subject')
    else:
        require_canonical_kind(metadata.get('operation_head_target'), EvidenceKind.MEMORY, operation='reopening target')
    return metadata[REOPENED_INCARNATION_KEY]


def _references(value: object, kind: EvidenceKind | tuple[EvidenceKind, ...], name: str, *, unique: bool = True) -> None:
    if (not isinstance(value, list) or any(not isinstance(item, str) for item in value)
            or unique and len(set(value)) != len(value)):
        raise CorrectionHistoryError(f'{name} must be a list of distinct identities')
    for identity in value:
        require_canonical_kind(identity, kind, operation=name)


def _validate_retirement_fields(value: dict) -> None:
    _instance(value['incarnation_id'])
    for key, kind in (('superseded_by', EvidenceKind.MEMORY), ('closed_by', EvidenceKind.CORRECTION)):
        if value[key] is not None:
            require_canonical_kind(value[key], kind, operation='correction prior state')
    at = value['invalid_at']
    if at is not None and (not isinstance(at, str) or format_time(parse_time(at)) != at):
        raise CorrectionHistoryError('the prior retirement time is not canonical')
    if at is None and (value['closed_by'] is not None or value['superseded_by'] is not None):
        raise CorrectionHistoryError('a current prior state cannot own a retirement edge')
    if value[SUCCESSION_KEY] is not None:
        route = SuccessionEndpoint.from_dict(value[SUCCESSION_KEY])
        if at is None or route.target_id != value['superseded_by']:
            raise CorrectionHistoryError('the prior surviving succession disagrees with its retirement')
    elif at is not None:
        raise CorrectionHistoryError('a prior closed state requires its surviving succession')


def validate_adoption_event(metadata: dict, *, subject: str) -> None:
    """A new adoption records prior retirement, never a fabricated inverse."""
    from daecore.memory.records.contracts import assertion_credit

    required = {'path', 'client', 'model', 'session', 'assertion'}
    if not isinstance(metadata, dict) or set(metadata) - {'lifecycle_credit', MODEL_ATTRIBUTION_KEY} != required:
        raise CorrectionHistoryError('the adoption event has incomplete or unknown fields')
    validate_event_attribution(metadata)
    assertion_credit(metadata)
    require_canonical_kind(subject, EvidenceKind.MEMORY, operation='readoption subject')
    path = metadata['path']
    if not isinstance(path, list) or not 1 <= len(path) <= READOPTION_MAX_HOPS + 1:
        raise CorrectionHistoryError('the adoption requires a bounded prior retirement path')
    seen = set()
    for index, prior in enumerate(path):
        if isinstance(prior, dict) and set(prior) == {'erased'} and prior['erased'] is True:
            if index == 0:
                raise CorrectionHistoryError('an adoption cannot outlive its erased subject')
            continue
        if (not isinstance(prior, dict)
                or set(prior) != {'id', 'incarnation_id', 'invalid_at', 'superseded_by', 'closed_by', SUCCESSION_KEY}):
            raise CorrectionHistoryError('the adoption requires exact prior retirement states')
        require_canonical_kind(prior['id'], EvidenceKind.MEMORY, operation='adoption path')
        if prior['id'] in seen or (index == 0 and prior['id'] != subject):
            raise CorrectionHistoryError('the adoption path repeats an identity or has another subject')
        seen.add(prior['id'])
        _validate_retirement_fields(prior)
        if prior['invalid_at'] is None:
            raise CorrectionHistoryError('readoption requires a previously retired record')
    for prior, successor in zip(path, [*path[1:], None], strict=True):
        if 'id' in prior:
            expected = successor.get('id') if successor is not None else None
            if prior['superseded_by'] != expected:
                raise CorrectionHistoryError('the adoption path does not match its prior successor edges')
            route = SuccessionEndpoint.from_dict(prior[SUCCESSION_KEY])
            if expected is not None and route.target_incarnation_id != successor['incarnation_id']:
                raise CorrectionHistoryError('the adoption path names a different saved successor instance')
            if successor is None and route.state != 'terminal':
                raise CorrectionHistoryError('the adoption path must end in a proved terminal retirement')
            if successor is not None and expected is None and route.state != 'unavailable':
                raise CorrectionHistoryError('an erased adoption successor requires an explicit history gap')
    from daecore.memory.records.authorship import assertion_provenance

    assertion = metadata['assertion']
    if not isinstance(assertion, dict) or set(assertion) != {'origin', 'origin_subtype', 'workspace_id'}:
        raise CorrectionHistoryError('the adoption assertion provenance is invalid')
    assertion_provenance(**assertion)


def erased_adoption_metadata(original: dict, scrubbed: dict, erased: set[str], *, excluded_instances=()) -> dict:
    """Retain an adoption fact after erasure without restoring any removed id."""
    result = deepcopy(scrubbed)
    # The closed path shape contains only identity and retirement fields. Keep
    # erased positions, not their identities, so adjacent survivors never become
    # an invented direct edge when an intermediate adoption is also erased.
    result['path'] = []
    for prior in original['path']:
        if prior.get('id') in erased or (prior.get('id'), prior.get('incarnation_id')) in excluded_instances:
            result['path'].append({'erased': True})
        else:
            kept = deepcopy(prior)
            lost = scrub_historical_succession(prior, kept, erased, field=SUCCESSION_KEY,
                                               excluded_instances=excluded_instances)
            if lost or kept.get('superseded_by') in erased:
                kept['superseded_by'] = None
            result['path'].append(kept)
    return result


def validate_snapshot(value: object, *, winner: bool = False) -> None:
    """Validate a selective preimage, including explicitly erased references."""
    required = {'incarnation_id', 'superseded_by', 'invalid_at', 'closed_by', 'authors', 'first_recorded', SUCCESSION_KEY}
    if winner:
        required |= {'linked_memory_ids', 'provenance'}
    if not isinstance(value, dict) or set(value) - {'erased_references'} != required:
        raise CorrectionHistoryError('the correction has an incomplete or unknown prior-state snapshot')
    _validate_retirement_fields(value)
    if not isinstance(value['authors'], list) or any(not isinstance(entry, dict) for entry in value['authors']):
        raise CorrectionHistoryError('the prior authorship must be a list of recorded entries')
    dates = value['first_recorded']
    if not isinstance(dates, dict) or set(dates) != {'created_at', 'carried'} or not isinstance(dates['carried'], dict):
        raise CorrectionHistoryError('the prior first-recorded basis is invalid')
    for correction, instant in dates['carried'].items():
        require_canonical_kind(correction, EvidenceKind.CORRECTION, operation='carried date basis')
        if not isinstance(instant, str) or format_time(parse_time(instant)) != instant:
            raise CorrectionHistoryError('the carried date is not canonical')
    if not isinstance(dates['created_at'], str) or format_time(parse_time(dates['created_at'])) != dates['created_at']:
        raise CorrectionHistoryError('the original creation date is not canonical')
    erased = value.get('erased_references', [])
    if not isinstance(erased, list) or any(key not in required for key in erased) or len(set(erased)) != len(erased):
        raise CorrectionHistoryError('the prior state has an invalid erasure fact')
    if winner:
        _references(value['linked_memory_ids'], (EvidenceKind.MEMORY, EvidenceKind.IMPORTED), 'prior memory links',
                    unique=False)
        provenance = value['provenance']
        if (not isinstance(provenance, dict) or provenance.keys() - set(_PROVENANCE_FIELDS)
                or any(not isinstance(entries, list) for entries in provenance.values())):
            raise CorrectionHistoryError('the prior assertion provenance is invalid')


def validate_occurrence_event(metadata: dict, *, subject: str, event_id: str) -> None:
    """Validate the current supersession producer while retaining legacy facts."""
    if ERASURE_SUCCESSION_KEY in metadata:
        SuccessionEndpoint.from_dict(metadata[ERASURE_SUCCESSION_KEY])
    if not ({'operation_head', 'operation', 'mode'} & metadata.keys()):
        return
    if not _OCCURRENCE_BINDING_FIELDS <= metadata.keys():
        raise CorrectionHistoryError('the correction participant is missing its operation binding')
    require_canonical_kind(metadata['correction_id'], EvidenceKind.CORRECTION, operation='correction occurrence')
    require_canonical_kind(metadata['operation_head'], EvidenceKind.EVENT, operation='correction header')
    if metadata['target_id'] != subject:
        raise CorrectionHistoryError('the correction target does not match its event subject')
    if metadata['operation_head_target'] is not None:
        require_canonical_kind(metadata['operation_head_target'], EvidenceKind.MEMORY, operation='correction header subject')
    elif metadata.get('operation_head_erased') is not True:
        raise CorrectionHistoryError('a missing correction header subject requires an erasure fact')
    mode = correction_mode(metadata)
    if metadata['winner_id'] is not None:
        require_canonical_kind(metadata['winner_id'], EvidenceKind.MEMORY, operation='correction winner')
        _instance(metadata['winner_incarnation_id'])
        if mode == 'retire' or metadata['winner_id'] == subject:
            raise CorrectionHistoryError('the correction winner contradicts its mode or target')
    elif mode != 'retire' and metadata.get('winner_erased') is not True:
        raise CorrectionHistoryError('a replacement has no winner or erasure fact')
    elif metadata['winner_incarnation_id'] is not None:
        raise CorrectionHistoryError('an absent winner cannot retain an instance')
    validate_snapshot(metadata['snapshot'])
    if metadata['snapshot']['invalid_at'] is not None:
        raise CorrectionHistoryError('a supersession target must have been current before the operation')
    disposition = WinnerDisposition(metadata['winner_disposition'])
    if metadata['operation_head'] != event_id:
        if 'operation' in metadata:
            raise CorrectionHistoryError('only the correction header can carry the winner snapshot')
        return
    if metadata['operation_head_target'] != subject:
        raise CorrectionHistoryError('the correction header names another subject')
    operation = metadata.get('operation')
    fields = {'schema_version', 'target_ids', 'winner_disposition', 'winner_incarnation_id',
              'winner_before', 'owned_event_ids', 'incoming_before'}
    if (not isinstance(operation, dict) or set(operation) - {'forgotten_targets'} != fields
            or type(operation['schema_version']) is not int
            or operation['schema_version'] != CORRECTION_OCCURRENCE_SCHEMA_VERSION):
        raise CorrectionHistoryError('the correction header has an unsupported or incomplete format')
    _references(operation['target_ids'], EvidenceKind.MEMORY, 'correction participants')
    _references(operation['owned_event_ids'], EvidenceKind.EVENT, 'correction-owned effects')
    if subject not in operation['target_ids']:
        raise CorrectionHistoryError('the correction header is not among its targets')
    forgotten = operation.get('forgotten_targets', 0)
    if type(forgotten) is not int or forgotten < 0:
        raise CorrectionHistoryError('the correction has an invalid forgotten-target count')
    count = len(operation['target_ids']) + forgotten
    if (mode == 'merge' and count < 2) or (mode != 'merge' and count != 1):
        raise CorrectionHistoryError('the correction mode disagrees with its target count')
    if disposition is not WinnerDisposition(operation['winner_disposition']):
        raise CorrectionHistoryError('the participant and header disagree about the winner disposition')
    if metadata['winner_incarnation_id'] != operation['winner_incarnation_id']:
        raise CorrectionHistoryError('the participant and header disagree about the winner instance')
    if disposition is WinnerDisposition.REOPENED_RETIRED:
        if not isinstance(operation['incoming_before'], list):
            raise CorrectionHistoryError('a reopening must retain its prior dependency evidence')
    elif operation['incoming_before'] is not None:
        raise CorrectionHistoryError('only a reopening compares references with its prior period')
    if (disposition is WinnerDisposition.NONE) != (mode == 'retire'):
        raise CorrectionHistoryError('the winner disposition disagrees with the correction mode')
    if disposition is WinnerDisposition.NONE or metadata.get('winner_erased'):
        if operation['winner_incarnation_id'] is not None or operation['winner_before'] is not None:
            raise CorrectionHistoryError('an absent winner cannot retain an instance or preimage')
    else:
        _instance(operation['winner_incarnation_id'])
        before = operation['winner_before']
        if disposition is WinnerDisposition.CREATED:
            if before is not None:
                raise CorrectionHistoryError('a created winner cannot have a retained prior state')
        else:
            validate_snapshot(before, winner=True)
            if before['incarnation_id'] != operation['winner_incarnation_id']:
                raise CorrectionHistoryError('the winner snapshot names another saved instance')
            if (before['invalid_at'] is None) != (disposition is WinnerDisposition.REUSED_CURRENT):
                raise CorrectionHistoryError('the winner disposition disagrees with its prior state')


def validate_canceled_correction(event: MemoryEvent) -> None:
    """A closed, body-free historical fact; never an empty applied correction."""
    allowed = {'correction_id', 'target_id', 'winner_id', 'winner_incarnation_id', 'winner_disposition',
               'mode', 'snapshot', 'operation_head', 'operation_head_target', 'operation', 'client', 'model', 'session',
               'winner_erased', 'operation_head_erased', 'cancellation_commitment', 'canceled_at',
               ERASURE_SUCCESSION_KEY, MODEL_ATTRIBUTION_KEY}
    metadata = event.metadata
    if not _OCCURRENCE_BINDING_FIELDS <= metadata.keys():
        raise CorrectionHistoryError('a canceled correction requires its current operation binding')
    if event.reason is not None or metadata.keys() - allowed:
        raise CorrectionHistoryError('a canceled correction cannot retain text-bearing or unknown fields')
    _instance(metadata.get('cancellation_commitment'))
    at = metadata.get('canceled_at')
    if not isinstance(at, str) or format_time(parse_time(at)) != at or parse_time(at) < event.created_at:
        raise CorrectionHistoryError('a canceled correction requires its actual cancellation time')
    validate_occurrence_event(metadata, subject=event.record_id, event_id=event.event_id)


def retirement_state(record: MemoryRecord) -> dict[str, Any]:
    """The effective validity fields, separate from a retained history occurrence."""
    return {'superseded_by': record.superseded_by,
            'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
            'closed_by': record.closed_by,
            SUCCESSION_KEY: record.succession.to_dict() if record.succession is not None else None}


def retirement_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """Capture validity ownership and the bounded authorship it can displace.

    Notes, citations, body text and delivery bookkeeping are not overwritten
    when a target is restored, so they do not belong in this snapshot.
    """
    return {
        'incarnation_id': record.incarnation_id,
        **retirement_state(record),
        'authors': deepcopy(author_chain(record)),
        'first_recorded': {'created_at': format_time(record.created_at),
                           'carried': deepcopy(record.metadata.get(SAC_FIRST_RECORDED_KEY, {}))},
    }


def winner_snapshot(record: MemoryRecord) -> dict[str, Any]:
    """The retained state a correction can affect, without copying its body."""
    return {
        **retirement_snapshot(record),
        'linked_memory_ids': list(record.linked_memory_ids),
        'provenance': {key: deepcopy(record.metadata[key]) for key in _PROVENANCE_FIELDS if key in record.metadata},
    }


@dataclass(frozen=True)
class CorrectionOccurrence:
    correction_id: str
    mode: str
    targets: tuple[MemoryEvent, ...]
    winner_id: str | None
    winner_incarnation_id: str | None
    winner_disposition: WinnerDisposition | None
    winner_before: dict[str, Any] | None
    owned_event_ids: tuple[str, ...]
    header: MemoryEvent | None
    legacy: bool
    complete: bool
    canceled: bool


def correction_mode(metadata: dict) -> str:
    """Read current event meaning or the named retained legacy representation."""
    if 'mode' in metadata:
        mode = metadata['mode']
        if mode not in {'retire', 'replace', 'merge'}:
            raise CorrectionHistoryError('the correction mode is invalid')
        return mode
    if metadata.get('merge'):
        return 'merge'
    # Legacy erasure removed a winner key entirely; that does not prove that
    # the original action was a pure retirement.
    return ('retire' if 'winner_id' in metadata and metadata['winner_id'] is None
            and metadata.get('winner_erased') is not True else 'replace')


def legacy_retirement_owner(record: MemoryRecord, events: list[MemoryEvent]) -> str | None:
    """Map effective ownership during explicit offline payload preparation only.

    The converter supplies all retained events. Equal timestamps, display
    authorship and a birth marker cannot choose between competing corrections.
    This maps an existing closure; it never invents a winner preimage or makes
    an old operation eligible for the new selective inverse.
    """
    canceled = {event.metadata.get('correction_id') for event in events
                if event.event_type is MemoryEventType.CORRECTION_REVERTED}
    candidates = [event for event in events if event.record_id == record.id
                  and event.event_type is MemoryEventType.SUPERSEDED
                  and event.metadata.get('correction_id') is not None
                  and event.metadata['correction_id'] not in canceled]
    if any('operation_head' in event.metadata for event in candidates):
        raise CorrectionHistoryError('offline legacy mapping cannot reinterpret a current occurrence')
    if not candidates:
        # Includes retained winners of old completed undos. They are preserved;
        # absent inverse evidence cannot authorize deleting them on upgrade.
        return None
    matching = [event for event in candidates if record.invalid_at == event.created_at
                and record.superseded_by == event.metadata.get('winner_id')]
    if record.is_current or record.pending_winner_for is not None or len(matching) != 1:
        raise CorrectionHistoryError('legacy retirement ownership is missing or ambiguous')
    identity = matching[0].metadata['correction_id']
    require_canonical_kind(identity, EvidenceKind.CORRECTION, operation='legacy retirement owner')
    return identity


def read_occurrence(events: list[MemoryEvent]) -> CorrectionOccurrence:
    """Read one operation's event group; missing inverse facts never become defaults."""
    targets = tuple(event for event in events if event.event_type in CORRECTION_HISTORY_TYPES)
    if not targets:
        if events and all(event.event_type is MemoryEventType.CORRECTION_REVERTED
                          and event.metadata.get('operation_head_erased') is True
                          and event.metadata.get('role') == 'winner' for event in events):
            identities = {event.metadata.get('correction_id') for event in events}
            if len(identities) != 1 or len(events) != 1:
                raise CorrectionHistoryError('the retained inverse has conflicting erased operation identities')
            event = events[0]
            identity = next(iter(identities))
            require_canonical_kind(identity, EvidenceKind.CORRECTION, operation='erased correction history')
            require_canonical_kind(event.metadata['operation_head'], EvidenceKind.EVENT, operation='erased correction header')
            if event.metadata.get('winner_id') != event.record_id:
                raise CorrectionHistoryError('the retained inverse names another winner')
            return CorrectionOccurrence(identity, correction_mode(event.metadata), (), event.record_id, None,
                                        WinnerDisposition(event.metadata['winner_disposition']), None, (), None,
                                        legacy=False, complete=False, canceled=True)
        raise CorrectionHistoryError('the correction has no retained target events')
    correction_id = targets[0].metadata.get('correction_id')
    require_canonical_kind(correction_id, EvidenceKind.CORRECTION, operation='correction occurrence')
    if any(event.metadata.get('correction_id') != correction_id for event in events):
        raise CorrectionHistoryError('the correction history mixes operation identities')
    if len({event.record_id for event in targets}) != len(targets):
        raise CorrectionHistoryError('a correction repeats one target')
    if any(event.metadata.get('target_id') != event.record_id for event in targets):
        raise CorrectionHistoryError('a correction target does not match its event subject')
    mode = correction_mode(targets[0].metadata)
    winner_id = targets[0].metadata.get('winner_id')
    if any(correction_mode(event.metadata) != mode or event.metadata.get('winner_id') != winner_id for event in targets):
        raise CorrectionHistoryError('the correction participants disagree about their operation')
    canceled = any(event.event_type is MemoryEventType.CORRECTION_REVERTED for event in events)
    minimized = [event for event in targets if event.event_type is MemoryEventType.CANCELED_CORRECTION]
    if minimized:
        commitments = {event.metadata['cancellation_commitment'] for event in minimized}
        inverses = [event for event in events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
        if (len(minimized) != len(targets) or len(commitments) != 1 or not canceled
                or any(event.metadata.get('cancellation_commitment') not in commitments for event in inverses)):
            raise CorrectionHistoryError('a canceled correction requires its matching complete undo audit')
    current = [event for event in targets if 'operation_head' in event.metadata]
    if not current:
        # These flags were emitted by the earlier producer. They establish a
        # disposition, never a missing winner snapshot or an invented reopening.
        created = any(event.metadata.get('replacement_created') or event.metadata.get('winner_activated')
                      for event in targets)
        disposition = (WinnerDisposition.CREATED if created else WinnerDisposition.NONE if mode == 'retire'
                       else WinnerDisposition.REUSED_CURRENT
                       if all('replacement_created' in event.metadata and 'winner_activated' in event.metadata
                              for event in targets) else None)
        return CorrectionOccurrence(correction_id, mode, targets, winner_id, None, disposition, None, (), None,
                                    legacy=True, complete=False, canceled=canceled)
    if len(current) != len(targets):
        raise CorrectionHistoryError('the correction mixes current and legacy participant formats')
    for event in targets:
        validate_occurrence_event(event.metadata, subject=event.record_id, event_id=event.event_id)
    winner_instances = {event.metadata['winner_incarnation_id'] for event in targets}
    if len(winner_instances) != 1:
        raise CorrectionHistoryError('the correction participants name different winner instances')
    head_ids = {event.metadata['operation_head'] for event in targets}
    if len(head_ids) != 1:
        raise CorrectionHistoryError('the correction participants name different headers')
    head_id = next(iter(head_ids))
    require_canonical_kind(head_id, EvidenceKind.EVENT, operation='correction header')
    headers = [event for event in targets if event.event_id == head_id]
    if not headers:
        if not all(event.metadata.get('operation_head_erased') is True for event in targets):
            raise CorrectionHistoryError('the correction header is unavailable without an erasure fact')
        return CorrectionOccurrence(correction_id, mode, targets, winner_id, next(iter(winner_instances)),
                                    WinnerDisposition(targets[0].metadata['winner_disposition']),
                                    None, (), None, legacy=False, complete=False, canceled=canceled)
    header = headers[0]
    operation = header.metadata.get('operation')
    if not isinstance(operation, dict) or operation.get('schema_version') != CORRECTION_OCCURRENCE_SCHEMA_VERSION:
        raise CorrectionHistoryError('the correction header has an unsupported format')
    if any('operation' in event.metadata for event in targets if event is not header):
        raise CorrectionHistoryError('a correction repeats its winner snapshot')
    disposition = WinnerDisposition(operation['winner_disposition'])
    if any(event.metadata['winner_disposition'] != disposition.value
           or event.metadata['operation_head_target'] != header.record_id for event in targets):
        raise CorrectionHistoryError('the correction participants disagree about their header or winner disposition')
    before = operation['winner_before']
    if (disposition in {WinnerDisposition.REUSED_CURRENT, WinnerDisposition.REOPENED_RETIRED}
            and not header.metadata.get('winner_erased') and not isinstance(before, dict)):
        raise CorrectionHistoryError('the retained winner has no prior-state snapshot')
    if disposition in {WinnerDisposition.NONE, WinnerDisposition.CREATED} and before is not None:
        raise CorrectionHistoryError('an absent or newly created winner cannot have retained prior state')
    target_ids = operation['target_ids']
    if not isinstance(target_ids, list) or len(set(target_ids)) != len(target_ids):
        raise CorrectionHistoryError('the correction header repeats or omits target identities')
    for identity in target_ids:
        require_canonical_kind(identity, EvidenceKind.MEMORY, operation='correction participant')
    if set(target_ids) != {event.record_id for event in targets}:
        raise CorrectionHistoryError('the correction header names target events that are not retained')
    owned = operation['owned_event_ids']
    if not isinstance(owned, list) or len(set(owned)) != len(owned):
        raise CorrectionHistoryError('the correction header repeats an owned effect')
    for identity in owned:
        require_canonical_kind(identity, EvidenceKind.EVENT, operation='correction-owned effect')
    prior_states = [event.metadata['snapshot'] for event in targets]
    if before is not None:
        prior_states.append(before)
    complete = (not operation.get('forgotten_targets') and not header.metadata.get('winner_erased')
                and all(ERASURE_SUCCESSION_KEY not in event.metadata for event in targets)
                and all(not value.get('erased_references') and value.get(SUCCESSION_KEY) != {'state': 'unavailable'}
                        for value in prior_states))
    if canceled:
        inverse = [event for event in events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
        restorations = [event for event in inverse if event.metadata.get('role') != 'winner']
        if any(event.metadata.get('operation_head') != head_id for event in inverse):
            raise CorrectionHistoryError('the inverse names a different correction occurrence')
        if (len({event.record_id for event in restorations}) != len(restorations)
                or any(event.metadata.get('target_id') != event.record_id for event in restorations)
                or {event.record_id for event in restorations} != {event.record_id for event in targets}):
            raise CorrectionHistoryError('the inverse does not restore the retained target group exactly once')
        winner_inverses = [event for event in inverse if event.metadata.get('role') == 'winner']
        if len(winner_inverses) > 1 or any(event.record_id != winner_id for event in winner_inverses):
            raise CorrectionHistoryError('the inverse names an unrelated winner')
        if complete and len(winner_inverses) != int(winner_id is not None):
            raise CorrectionHistoryError('the inverse does not account for its retained winner')
        inverse_head = next(event for event in restorations if event.record_id == header.record_id)
        _references(inverse_head.metadata.get('inverse_effect_ids'), EvidenceKind.EVENT, 'inverse effects')
    return CorrectionOccurrence(correction_id, mode, targets, winner_id, operation['winner_incarnation_id'],
                                disposition, deepcopy(before),
                                tuple(owned), header, legacy=False, complete=complete, canceled=canceled)


def erased_occurrence_metadata(
    original: dict, rewritten: dict, erased: set[str], *, kind='superseded', excluded_instances=(),
) -> dict:
    """Keep typed absence facts after the shared reference scrubber removes IDs."""
    result = deepcopy(rewritten)
    if (original.get('winner_id') in erased
            or (original.get('winner_id'), original.get('winner_incarnation_id')) in excluded_instances):
        result.update(winner_id=None, winner_erased=True)
        if 'winner_incarnation_id' in original:
            result['winner_incarnation_id'] = None
    if original.get('operation_head_target') in erased:
        result.update(operation_head_target=None, operation_head_erased=True)
    if kind == 'reaffirmed':
        return result
    if kind == 'correction_reverted':
        if isinstance(original.get('state_after'), dict):
            lost = scrub_historical_succession(original['state_after'], result['state_after'], erased,
                                               field=SUCCESSION_KEY, excluded_instances=excluded_instances)
            if lost or original['state_after'].get('superseded_by') in erased:
                result['state_after']['superseded_by'] = None
        if result.get('winner_erased'):
            result.pop('winner_after', None)
            if 'inverse_effect_ids' in result:
                result['inverse_effect_ids'] = []
        return result

    def snapshot(before, after):
        if not isinstance(before, dict) or not isinstance(after, dict):
            return after
        lost = scrub_historical_succession(before, after, erased, field=SUCCESSION_KEY,
                                           excluded_instances=excluded_instances)
        if lost or before.get('superseded_by') in erased:
            after['superseded_by'] = None
            after['erased_references'] = sorted(set(after.get('erased_references', [])) | {'superseded_by'})
        return after

    if not isinstance(original.get('snapshot'), dict):
        return result
    result['snapshot'] = snapshot(original['snapshot'], result['snapshot'])
    if 'operation' in result:
        operation, prior = result['operation'], original['operation']
        missing = len(set(prior['target_ids']) & erased)
        if missing:
            operation['forgotten_targets'] = prior.get('forgotten_targets', 0) + missing
        operation['winner_before'] = snapshot(prior['winner_before'], operation['winner_before'])
        if isinstance(prior['incoming_before'], list):
            operation['incoming_before'] = [entry for entry in operation['incoming_before']
                                            if set(entry) == {'kind', 'identity', 'subject', 'signature'}]
        if result.get('winner_erased'):
            operation.update(winner_incarnation_id=None, winner_before=None, owned_event_ids=[])
            if operation['incoming_before'] is not None:
                operation['incoming_before'] = []
    return result


def owned_winner_effects(occurrence: CorrectionOccurrence, history: list[MemoryEvent]) -> list[MemoryEvent]:
    """Require exact effect identity, subject, operation and producer semantics."""
    return verify_winner_effects(
        history, correction_id=occurrence.correction_id, winner_id=occurrence.winner_id,
        winner_incarnation_id=occurrence.winner_incarnation_id, disposition=occurrence.winner_disposition,
        header_id=occurrence.header.event_id, owned_event_ids=occurrence.owned_event_ids,
    )


def verify_winner_effects(history, *, correction_id, winner_id, winner_incarnation_id,
                         disposition, header_id, owned_event_ids):
    """Verify the same owned effects from retained history or sealed inverse evidence."""
    by_id = {event.event_id: event for event in history}
    effects = []
    for identity in owned_event_ids:
        event = by_id.get(identity)
        if (event is None or event.record_id != winner_id
                or event.metadata.get('correction_id') != correction_id
                or event.event_type not in {MemoryEventType.REAFFIRMED, MemoryEventType.CITATIONS_CHANGED}):
            raise CorrectionHistoryError('the correction cannot account for all of its winner effects')
        if (event.event_type is MemoryEventType.REAFFIRMED
                and event.metadata.get('operation_head') != header_id):
            raise CorrectionHistoryError('the correction does not own this retained assertion')
        if event.event_type is MemoryEventType.REAFFIRMED:
            expected = winner_incarnation_id if disposition is WinnerDisposition.REOPENED_RETIRED else None
            if reopening_instance(event) != expected:
                raise CorrectionHistoryError('the assertion disagrees with the winner opening')
        if event.event_type is MemoryEventType.CITATIONS_CHANGED and event.metadata.get('operation') != 'correction':
            raise CorrectionHistoryError('the correction does not own this independent citation edit')
        effects.append(event)
    return effects


def canceled_operation_effects(occurrence: CorrectionOccurrence, operation_events, winner_history) -> set[str]:
    """The exact effects and compensating deltas of a fully canceled operation."""
    if not occurrence.canceled or occurrence.header is None:
        raise CorrectionHistoryError('the canceled operation has no retained ownership descriptor')
    effects = owned_winner_effects(occurrence, winner_history)
    inverse = [event for event in operation_events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
    omitted = {event.event_id for event in (*operation_events, *effects)}
    return omitted | verify_canceled_effects(
        effects, inverse, winner_history, correction_id=occurrence.correction_id,
        winner_id=occurrence.winner_id, header_id=occurrence.header.event_id,
    )


def verify_canceled_effects(effects, inverse, winner_history, *, correction_id, winner_id, header_id,
                            compensating_ids=()):
    """Verify compensating events against already proven operation-owned effects."""
    omitted = set()
    compensating = set(compensating_ids)
    by_id = {event.event_id: event for event in winner_history}
    for event in inverse:
        compensating.update(event.metadata.get('inverse_effect_ids', ()))
        if event.metadata.get('role') == 'winner':
            for key, kind in (('canceled_assertions', MemoryEventType.REAFFIRMED),
                              ('canceled_citations', MemoryEventType.CITATIONS_CHANGED)):
                bound = event.metadata.get(key)
                if (not isinstance(bound, dict) or bound.get('operation_head') != header_id
                        or set(bound.get('event_ids', ())) != {effect.event_id for effect in effects if effect.event_type is kind}):
                    raise CorrectionHistoryError('a cancellation does not account for its exact owned effects')
    for identity in compensating:
        effect = by_id.get(identity)
        if (effect is None or effect.record_id != winner_id
                or effect.event_type is not MemoryEventType.CITATIONS_CHANGED
                or effect.metadata.get('correction_id') != correction_id
                or effect.metadata.get('operation') != 'revert'):
            raise CorrectionHistoryError('a cancellation names an unrelated inverse effect')
        omitted.add(identity)
    return omitted




__all__ = ['CORRECTION_OCCURRENCE_SCHEMA_VERSION', 'CORRECTION_HISTORY_TYPES', 'CorrectionHistoryError', 'CorrectionOccurrence',
           'REOPENED_INCARNATION_KEY', 'reopening_instance',
           'WinnerDisposition', 'correction_mode', 'read_occurrence', 'retirement_state', 'retirement_snapshot', 'winner_snapshot',
           'legacy_retirement_owner',
           'validate_occurrence_event', 'validate_snapshot', 'validate_adoption_event', 'erased_adoption_metadata',
           'erased_occurrence_metadata', 'owned_winner_effects', 'canceled_operation_effects',
           'verify_winner_effects', 'verify_canceled_effects', 'validate_canceled_correction']
