"""Validate correction snapshots, participant events and readoption history."""
from __future__ import annotations

from typing import TYPE_CHECKING

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.authoring import MODEL_ATTRIBUTION_KEY, validate_event_attribution
from daecore.memory.records.contracts import (
    READOPTION_MAX_HOPS,
    MemoryEventType,
)
from daecore.memory.records.succession import (
    SUCCESSION_KEY,
    SuccessionEndpoint,
)
from daecore.time_utils import format_time, parse_time

from ._contracts import CorrectionHistoryError
from .erasure import ERASURE_SUCCESSION_KEY

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent

from ._contracts import (
    _PROVENANCE_FIELDS,
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
    WinnerDisposition,
    correction_mode,
)

_OCCURRENCE_BINDING_FIELDS = frozenset({
    'correction_id', 'target_id', 'winner_id', 'winner_incarnation_id', 'winner_disposition',
    'mode', 'snapshot', 'operation_head', 'operation_head_target',
})



def _instance(value: object) -> None:
    if not is_sha256(value):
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
    validate_retirement_state(value)


def validate_retirement_state(value: dict) -> None:
    """The retirement fields of a recorded state: canonical references and time, no retirement edge on a current
    state, and a closed state's surviving route, an unavailable one included, agreeing with its retirement."""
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



def _validate_adoption_path(path, subject) -> None:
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


def _validate_adoption_links(path) -> None:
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
    _validate_adoption_path(path, subject)
    _validate_adoption_links(path)
    from daecore.memory.records.authorship import assertion_provenance

    assertion = metadata['assertion']
    if not isinstance(assertion, dict) or set(assertion) != {'origin', 'origin_subtype', 'workspace_id'}:
        raise CorrectionHistoryError('the adoption assertion provenance is invalid')
    assertion_provenance(**assertion)



def validate_first_recorded(dates) -> None:
    if not isinstance(dates, dict) or set(dates) != {'created_at', 'carried'} or not isinstance(dates['carried'], dict):
        raise CorrectionHistoryError('the prior first-recorded basis is invalid')
    for correction, instant in dates['carried'].items():
        require_canonical_kind(correction, EvidenceKind.CORRECTION, operation='carried date basis')
        parsed = parse_time(instant)
        if parsed is None or format_time(parsed) != instant:
            raise CorrectionHistoryError('the carried date is not canonical')
    created = parse_time(dates['created_at'])
    if created is None or format_time(created) != dates['created_at']:
        raise CorrectionHistoryError('the original creation date is not canonical')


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
    validate_first_recorded(dates)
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



def _validate_participant_winner(metadata, subject, mode) -> None:
    if metadata['winner_id'] is not None:
        require_canonical_kind(metadata['winner_id'], EvidenceKind.MEMORY, operation='correction winner')
        _instance(metadata['winner_incarnation_id'])
        if mode == 'retire' or metadata['winner_id'] == subject:
            raise CorrectionHistoryError('the correction winner contradicts its mode or target')
    elif mode != 'retire' and metadata.get('winner_erased') is not True:
        raise CorrectionHistoryError('a replacement has no winner or erasure fact')
    elif metadata['winner_incarnation_id'] is not None:
        raise CorrectionHistoryError('an absent winner cannot retain an instance')


def _validate_header_shape(operation) -> None:
    fields = {'schema_version', 'target_ids', 'winner_disposition', 'winner_incarnation_id',
              'winner_before', 'owned_event_ids', 'incoming_before'}
    if (not isinstance(operation, dict) or set(operation) - {'forgotten_targets'} != fields
            or type(operation['schema_version']) is not int
            or operation['schema_version'] != CORRECTION_OCCURRENCE_SCHEMA_VERSION):
        raise CorrectionHistoryError('the correction header has an unsupported or incomplete format')


def _validate_header_targets(operation, subject, mode) -> None:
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


def _validate_winner_before(metadata, operation, disposition) -> None:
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


def _validate_header_winner(metadata, operation, disposition, mode) -> None:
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
    _validate_winner_before(metadata, operation, disposition)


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
    _validate_participant_winner(metadata, subject, mode)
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
    _validate_header_shape(operation)
    _validate_header_targets(operation, subject, mode)
    _validate_header_winner(metadata, operation, disposition, mode)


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
