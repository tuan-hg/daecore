"""Validate correction snapshots, participant events and readoption history."""
from __future__ import annotations

from typing import TYPE_CHECKING

from daecore.digests import is_sha256
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.authoring import MODEL_ATTRIBUTION_KEY
from daecore.memory.records.contracts import (
    MemoryEventType,
)
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.correction_history.erasure import ERASURE_SUCCESSION_KEY
from daecore.memory.records.correction_history.validation import validate_snapshot
from daecore.memory.records.succession import (
    SuccessionEndpoint,
)
from daecore.time_utils import format_time, parse_time

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent

from daecore.memory.records.correction_history.contracts import WinnerDisposition
from tests._helpers.earlier_correction_contracts import (
    CORRECTION_OCCURRENCE_SCHEMA_VERSION,
    REOPENED_INCARNATION_KEY,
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
